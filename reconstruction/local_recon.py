"""曲率感知的视触觉局部形变重建。

在冻结参考弧长网格上求解位移；原图颜色按两侧各自 UV 采样后相减。
几何未知量覆盖 marker 位置，光度方程仅覆盖有效颜色。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from utils.color_difference import (
    CAMERA_RGB_TRANSFER_FUNCTION,
    RGB_RESIDUAL_ALIGNMENT_KEY,
    require_camera_rgb_transfer,
    residual_alignment,
    signed_color_difference,
)
from utils.calibration_store import resolve_artifacts
from utils.config import load_config
from utils.color_protection import resolve_zero_color_radii, signed_color_protection_factors
from utils.image_io import cached_linear_rgb


from utils.normal_models import predict_normal_model
from utils.surface_curvature import SurfaceCurvature
from utils.surface_domain import DOMAIN_KIND


@dataclass(frozen=True)
class LocalReconstructionResult:
    xyz_out: np.ndarray
    displacement: np.ndarray
    displacement_vectors: np.ndarray
    reference_normals: np.ndarray
    slopes: np.ndarray
    observed_normals: np.ndarray
    curvature_correction: np.ndarray
    confidence: np.ndarray | None
    valid_mask: np.ndarray
    boundary_mask: np.ndarray
    solver_istop: int
    solver_iterations: int
    solver_residual_norm: float
    trusted_no_contact_mask: np.ndarray | None = None
    photometric_valid_mask: np.ndarray | None = None
    inferred_mask: np.ndarray | None = None
    contact_offset_mm: float | None = None
    extrapolated_mask: np.ndarray | None = None
    domain_kind: str | None = None
    model_valid_mask: np.ndarray | None = None
    prior_valid_mask: np.ndarray | None = None
    equation_valid_mask: np.ndarray | None = None
    overall_curvature: SurfaceCurvature | None = None
    st: np.ndarray | None = None
    coordinate_chart_id: str | None = None
    rgb_residual_alignment: str | None = None

    @classmethod
    def from_device_fields(cls, fields: dict[str, Any], **metadata) -> LocalReconstructionResult:
        if not fields.pop('has_photometric_equations'):
            raise ValueError('局部重建没有有效内部颜色方程')
        fields['solver_istop'] = int(fields['solver_istop'])
        fields['solver_iterations'] = int(fields['solver_iterations'])
        fields['solver_residual_norm'] = float(fields['solver_residual_norm'])
        return cls(**fields, **metadata)

    def save(self,path: str | Path, *, compressed: bool = True) -> Path:
        output=Path(path).expanduser()
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_suffix(output.suffix+".tmp")
        values={
            "xyz_out":self.xyz_out,"displacement":self.displacement,
            "displacement_vectors":self.displacement_vectors,
            "reference_normals":self.reference_normals,"slopes":self.slopes,
            "observed_normals":self.observed_normals,
            "curvature_correction":self.curvature_correction,
            "valid_mask":self.valid_mask,
            "boundary_mask":self.boundary_mask,
            "solver_istop":np.asarray(self.solver_istop,np.int32),
            "solver_iterations":np.asarray(self.solver_iterations,np.int32),
            "solver_residual_norm":np.asarray(
                self.solver_residual_norm,np.float64),
        }
        if self.confidence is not None:
            values["confidence"] = self.confidence
        if self.photometric_valid_mask is not None:
            values["photometric_valid_mask"] = self.photometric_valid_mask
        if self.inferred_mask is not None:
            values["inferred_mask"] = self.inferred_mask
        for name in ("model_valid_mask", "prior_valid_mask", "equation_valid_mask"):
            value = getattr(self, name)
            if value is not None:
                values[name] = np.asarray(value, np.bool_)
        if self.trusted_no_contact_mask is not None:
            values["trusted_no_contact_mask"]=np.asarray(
                self.trusted_no_contact_mask,np.bool_)
        if self.contact_offset_mm is not None:
            values["contact_offset_mm"] = np.asarray(self.contact_offset_mm, np.float64)
        if self.extrapolated_mask is not None:
            values["extrapolated_mask"] = np.asarray(self.extrapolated_mask, np.bool_)
        if self.domain_kind is not None:
            values["domain_kind"] = np.asarray(self.domain_kind)
        if self.overall_curvature is not None:
            values.update(self.overall_curvature.npz_fields())
        if self.st is not None:
            values["st"] = self.st
        if self.coordinate_chart_id is not None:
            values["coordinate_chart_id"] = np.asarray(self.coordinate_chart_id)
        if self.rgb_residual_alignment is not None:
            values[RGB_RESIDUAL_ALIGNMENT_KEY] = np.asarray(self.rgb_residual_alignment)
        save_npz = np.savez_compressed if compressed else np.savez
        with temporary.open("wb") as stream:
            save_npz(stream,**values)
        temporary.replace(output)
        return output


@dataclass(frozen=True)
class LocalReconstructionSettings:
    input_file: Path
    calibration_file: Path
    output_file: Path
    lsmr_atol: float
    lsmr_btol: float
    lsmr_max_iterations: int | None
    zero_color_inner_radius: float
    zero_color_outer_radius: float
    no_contact_constraints_enabled: bool
    trusted_no_contact_confidence: float
    displacement_zero_lambda_per_mm2: float
    zero_color_negative_inner_radius: float | None = None
    zero_color_negative_outer_radius: float | None = None
    screened_poisson_lambda_per_mm2: float = 0.0
    linear_solver: str = 'lsmr'


@dataclass(frozen=True)
class NoContactResidualModel:
    """启动无触碰帧得到的位置相关残差中心和鲁棒通道尺度。"""

    center: np.ndarray
    channel_scale: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        center=np.asarray(self.center,np.float32)
        scale=np.asarray(self.channel_scale,np.float32)
        valid=np.asarray(self.valid_mask,np.bool_)
        if center.ndim!=3 or center.shape[-1]!=3 \
                or valid.shape!=center.shape[:2] or scale.shape!=(3,) \
                or not np.isfinite(center).all() or not np.isfinite(scale).all() \
                or np.any(scale<=0):
            raise ValueError("无接触残差模型尺寸或数值无效")
        object.__setattr__(self,"center",center)
        object.__setattr__(self,"channel_scale",scale)
        object.__setattr__(self,"valid_mask",valid)


@dataclass(frozen=True)
class NoContactConstraintSettings:
    enabled: bool
    minimum_startup_valid_fraction: float
    minimum_channel_scale: float
    trusted_score_threshold: float
    contact_guard_score_threshold: float
    contact_guard_radius_mm: float
    surface_edge_margin_mm: float
    slope_confidence: float
    displacement_zero_lambda_per_mm2: float


def parse_no_contact_constraints(config: object) -> NoContactConstraintSettings:
    """解析可信无接触门控和绝对零位移软约束（边界与保护带以物理 mm 指定）。"""
    if not isinstance(config,dict):
        raise ValueError("local_reconstruction 必须是映射")
    raw=config.get("no_contact_constraints",{})
    if raw is None:
        raw={}
    if not isinstance(raw,dict):
        raise ValueError(
            "local_reconstruction.no_contact_constraints 必须是映射")
    fields={
        "enabled","minimum_startup_valid_fraction","minimum_channel_scale",
        "trusted_score_threshold","contact_guard_score_threshold",
        "contact_guard_radius_mm","surface_edge_margin_mm",
        "slope_confidence","displacement_zero_lambda_per_mm2",
    }
    unknown=set(raw)-fields
    if unknown:
        raise ValueError(
            "local_reconstruction.no_contact_constraints 包含未知字段: "+
            ", ".join(sorted(unknown)))
    enabled=raw.get("enabled",False)
    minimum_fraction=float(raw.get("minimum_startup_valid_fraction",.8))
    minimum_scale=float(raw.get("minimum_channel_scale",.005))
    trusted=float(raw.get("trusted_score_threshold",2.5))
    guard=float(raw.get("contact_guard_score_threshold",5.))
    guard_radius_raw=raw.get("contact_guard_radius_mm",2.0)
    edge_margin_raw=raw.get("surface_edge_margin_mm",1.0)
    if isinstance(guard_radius_raw,bool) or isinstance(edge_margin_raw,bool):
        raise ValueError("no_contact_constraints 物理距离参数必须为非负实数")
    guard_radius=float(guard_radius_raw)
    edge_margin=float(edge_margin_raw)
    slope_confidence=float(raw.get("slope_confidence",1.))
    zero_lambda=float(raw.get("displacement_zero_lambda_per_mm2",0.25))
    if not isinstance(enabled,bool) \
            or not 0<minimum_fraction<=1 or minimum_scale<=0 \
            or trusted<=0 or guard<=trusted \
            or guard_radius<0 or edge_margin<0 \
            or not 0<slope_confidence<=1 or zero_lambda<0 \
            or not np.isfinite([
                minimum_fraction,minimum_scale,trusted,guard,
                guard_radius,edge_margin,
                slope_confidence,zero_lambda]).all():
        raise ValueError("no_contact_constraints 参数无效")
    return NoContactConstraintSettings(
        enabled=enabled,
        minimum_startup_valid_fraction=minimum_fraction,
        minimum_channel_scale=minimum_scale,
        trusted_score_threshold=trusted,
        contact_guard_score_threshold=guard,
        contact_guard_radius_mm=guard_radius,
        surface_edge_margin_mm=edge_margin,
        slope_confidence=slope_confidence,
        displacement_zero_lambda_per_mm2=zero_lambda)


def fit_no_contact_residual_model(
    residual_samples: np.ndarray,
    valid_masks: np.ndarray,
    *,
    minimum_valid_fraction: float = .8,
    minimum_channel_scale: float = .005,
) -> NoContactResidualModel:
    """从启动无触碰帧拟合规范曲面残差中心及全局鲁棒通道尺度。"""
    samples=np.asarray(residual_samples,np.float64)
    masks=np.asarray(valid_masks,np.bool_)
    if samples.ndim!=4 or samples.shape[-1]!=3 \
            or masks.shape!=samples.shape[:3] or samples.shape[0]<2 \
            or not np.isfinite(samples).all() \
            or not 0<minimum_valid_fraction<=1 \
            or not np.isfinite(minimum_channel_scale) \
            or minimum_channel_scale<=0:
        raise ValueError("无接触残差样本、有效域或拟合参数无效")
    counts=np.sum(masks,axis=0)
    required=int(np.ceil(minimum_valid_fraction*samples.shape[0]))
    model_valid=counts>=required
    masked=np.ma.array(
        samples,mask=np.broadcast_to(~masks[...,None],samples.shape))
    center=np.ma.median(masked,axis=0).filled(0.)
    deviation=samples-center[None]
    scale=np.asarray([
        1.4826*np.median(np.abs(deviation[...,channel][masks]))
        if np.any(masks) else 0.
        for channel in range(3)],np.float64)
    scale=np.maximum(scale,float(minimum_channel_scale))
    center=np.where(model_valid[...,None],center,0.)
    return NoContactResidualModel(
        center.astype(np.float32),scale.astype(np.float32),model_valid)


def classify_trusted_no_contact(
    color_residual: np.ndarray,
    valid_mask: np.ndarray,
    model: NoContactResidualModel,
    *,
    trusted_score_threshold: float,
    contact_guard_score_threshold: float,
    contact_guard_radius_mm: float = 0.0,
    surface_edge_margin_mm: float = 0.0,
    grid_spacing_mm: tuple[float, float] | None = None,
    xyz: np.ndarray | None = None,
    boundary_valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray,np.ndarray]:
    """以无接触统计分数和物理距离（mm）接触保护带生成保守可信无接触掩膜。

    ``color_residual`` 为 HxWx3 线性 RGB 残差，``valid_mask`` 为 HxW 光度有效域。
    正的 ``contact_guard_radius_mm`` 或 ``surface_edge_margin_mm`` 使用三维曲面
    网格物理步长（由 ``grid_spacing_mm`` 或 ``xyz`` 估计）按各向同性欧氏毫米距离
    执行圆形膨胀与边界收缩，与材料网格分辨率解耦。提供 ``boundary_valid_mask``
    （通常为几何有效域）时，外边界收缩仅作用于该几何轮廓，避免在内部 marker 孔周边
    重复腐蚀。
    """
    from scipy.ndimage import distance_transform_edt
    from utils.surface_geometry import estimate_grid_spacing_mm

    colors=np.asarray(color_residual,np.float32)
    valid=np.asarray(valid_mask,np.bool_)
    if colors.shape!=model.center.shape or valid.shape!=colors.shape[:2] \
            or trusted_score_threshold<=0 \
            or contact_guard_score_threshold<=trusted_score_threshold \
            or not np.isfinite(contact_guard_radius_mm) or contact_guard_radius_mm<0 \
            or not np.isfinite(surface_edge_margin_mm) or surface_edge_margin_mm<0:
        raise ValueError("无接触分类输入尺寸或阈值无效")
    boundary=None
    if boundary_valid_mask is not None:
        boundary=np.asarray(boundary_valid_mask,np.bool_)
        if boundary.shape!=valid.shape:
            raise ValueError("boundary_valid_mask 尺寸与 valid_mask 不一致")
    spacing=None
    if contact_guard_radius_mm>0 or surface_edge_margin_mm>0:
        if grid_spacing_mm is not None:
            row_step,col_step=float(grid_spacing_mm[0]),float(grid_spacing_mm[1])
            if not (np.isfinite(row_step) and np.isfinite(col_step) and row_step>0 and col_step>0):
                raise ValueError("grid_spacing_mm 必须为正有限二元组")
            spacing=(row_step,col_step)
        elif xyz is not None:
            spacing=estimate_grid_spacing_mm(xyz,valid if boundary is None else boundary)
        else:
            raise ValueError("启用毫米级边界或保护带时必须提供 grid_spacing_mm 或 xyz")
    score=np.sqrt(np.sum(
        ((colors-model.center)/model.channel_scale)**2,axis=-1))
    input_valid=valid&np.isfinite(score)
    usable=input_valid&model.valid_mask
    if surface_edge_margin_mm>0 and usable.any():
        edge_source=usable if boundary is None else boundary
        padded=np.pad(edge_source,1,constant_values=False)
        edge_dist=distance_transform_edt(padded,sampling=spacing)[1:-1,1:-1]
        usable=usable&(edge_dist>(float(surface_edge_margin_mm)+1e-12))
    guarded=input_valid&(score>=contact_guard_score_threshold)
    if contact_guard_radius_mm>0 and guarded.any():
        guard_dist=distance_transform_edt(~guarded,sampling=spacing)
        guarded=guard_dist<=(float(contact_guard_radius_mm)+1e-12)
    trusted=usable&(score<=trusted_score_threshold)&~guarded
    return trusted,np.where(input_valid,score,0).astype(np.float32)


def parse_zero_color_protection(config: object) -> tuple[float, float, float, float]:
    """Return positive inner/outer and negative inner/outer magnitudes."""
    if not isinstance(config,dict):
        raise ValueError("local_reconstruction 必须是映射")
    raw=config.get("zero_color_protection",{})
    if raw is None:
        raw={}
    if not isinstance(raw,dict):
        raise ValueError(
            "local_reconstruction.zero_color_protection 必须是映射")
    unknown=set(raw)-{"inner_radius","outer_radius","negative_inner_radius","negative_outer_radius"}
    if unknown:
        raise ValueError(
            "local_reconstruction.zero_color_protection 包含未知字段: "+
            ", ".join(sorted(unknown)))
    return resolve_zero_color_radii(raw.get("inner_radius",0.), raw.get("outer_radius",0.),
                                    raw.get("negative_inner_radius"), raw.get("negative_outer_radius"))


def _optional_configured_path(
    cli_value: str | None,
    configured_value: object,
    *,
    config_base: Path,
    name: str,
) -> Path | None:
    """解析可选路径；显式传入空字符串仍视为配置错误。"""
    if cli_value is not None:
        if not cli_value:
            raise ValueError(f"{name} 命令行路径不能为空")
        return Path(cli_value).expanduser()
    if configured_value is None:
        return None
    if not isinstance(configured_value,str) or not configured_value:
        raise ValueError(f"local_reconstruction.{name} 必须是非空路径或 null")
    path=Path(configured_value).expanduser()
    return path if path.is_absolute() else config_base/path


def default_reconstruction_output(
    config_path: str | Path, output_dir: object, filename: str,
) -> Path:
    """Resolve a default result NPZ under the configured output directory's pc/ subfolder."""
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError('reconstruction.output_dir 必须是非空路径')
    directory = Path(output_dir).expanduser()
    if not directory.is_absolute():
        directory = Path(config_path).expanduser().parent / directory
    return directory / 'pc' / filename


def load_local_reconstruction_settings(
    config_path: str | Path,
    *,
    input_override: str | None = None,
    calibration_override: str | None = None,
    output_override: str | None = None,
    lsmr_atol_override: float | None = None,
    lsmr_btol_override: float | None = None,
    lsmr_max_iterations_override: int | None = None,
) -> LocalReconstructionSettings:
    """读取独立局部重建配置；命令行值优先于 YAML。"""
    source=Path(config_path).expanduser()
    all_config=load_config(source)
    if not isinstance(all_config,dict):
        raise ValueError("config.yaml 顶层必须是映射")
    raw=all_config.get("local_reconstruction")
    if not isinstance(raw,dict):
        raise ValueError("config.yaml 缺少 local_reconstruction 配置段")
    input_file=_optional_configured_path(
        input_override,raw.get("input_file"),config_base=source.parent,
        name="input_file")
    if input_file is None:
        raise ValueError(
            "local-recon 必须用 --input 指定 NPZ；单张图片重建请使用 recon --image")
    calibration_file=resolve_artifacts(source, model_override=calibration_override).model_file
    output_file=_optional_configured_path(
        output_override,raw.get("output_file"),config_base=source.parent,
        name="output_file")
    if output_file is None:
        reconstruction=all_config.get('reconstruction', {})
        if not isinstance(reconstruction, dict):
            raise ValueError('reconstruction 必须是映射')
        output_file=default_reconstruction_output(
            source, reconstruction.get('output_dir', 'assets/reconstruction'),
            input_file.stem+"_local_reconstruction.npz")
    atol=(float(raw.get("lsmr_atol",1e-7)) if lsmr_atol_override is None
          else float(lsmr_atol_override))
    btol=(float(raw.get("lsmr_btol",1e-7)) if lsmr_btol_override is None
          else float(lsmr_btol_override))
    maximum=(raw.get("lsmr_max_iterations")
             if lsmr_max_iterations_override is None
             else lsmr_max_iterations_override)
    if atol<=0 or btol<=0 or not np.isfinite(atol) or not np.isfinite(btol) \
            or (maximum is not None and
                (not isinstance(maximum,int) or isinstance(maximum,bool)
                 or maximum<1)):
        raise ValueError("local_reconstruction 的 LSMR 参数无效")
    zero_inner,zero_outer,negative_inner,negative_outer=parse_zero_color_protection(raw)
    no_contact=parse_no_contact_constraints(raw)
    screened_raw=raw.get("screened_poisson_lambda_per_mm2",0.0)
    if isinstance(screened_raw,bool) or not isinstance(screened_raw,(int,float,np.number)) \
            or not np.isfinite(float(screened_raw)) or float(screened_raw)<0:
        raise ValueError("local_reconstruction.screened_poisson_lambda_per_mm2 必须为非负有限实数")
    screened_lambda=float(screened_raw)
    linear_solver = raw.get('linear_solver', 'lsmr')
    if linear_solver not in ('lsmr', 'spectral_pcg'):
        raise ValueError(f'未知局部线性求解器: {linear_solver}')
    return LocalReconstructionSettings(
        input_file=input_file,calibration_file=calibration_file,
        output_file=output_file,lsmr_atol=atol,lsmr_btol=btol,
        lsmr_max_iterations=maximum,
        zero_color_inner_radius=zero_inner,
        zero_color_outer_radius=zero_outer,
        zero_color_negative_inner_radius=negative_inner,
        zero_color_negative_outer_radius=negative_outer,
        no_contact_constraints_enabled=no_contact.enabled,
        trusted_no_contact_confidence=no_contact.slope_confidence,
        displacement_zero_lambda_per_mm2=(
            no_contact.displacement_zero_lambda_per_mm2),
        screened_poisson_lambda_per_mm2=screened_lambda, linear_solver=linear_solver)


def sample_full_resolution_residual(
    residual_linear_rgb: np.ndarray,
    uv: np.ndarray,
    valid_image: np.ndarray | None = None,
) -> tuple[np.ndarray,np.ndarray]:
    """按原生曲面 UV 从全分辨率线性 RGB 色差图双线性采样。"""
    from utils.surface_sampling import sample_linear_rgb_to_surface
    sampled=sample_linear_rgb_to_surface(residual_linear_rgb,uv,valid_image)
    return sampled.values,sampled.valid


@dataclass(frozen=True)
class _SlopeEvidence:
    slopes: np.ndarray
    variance: np.ndarray | None
    confidence: np.ndarray | None
    model_valid: np.ndarray
    prior_valid: np.ndarray
    equation_valid: np.ndarray


def _lookup_slope_evidence(
    color_residual: np.ndarray,
    calibration,
    valid_mask: np.ndarray | None = None,
    *,
    st: np.ndarray | None = None,
    curvature_per_mm: np.ndarray | None = None,
    curvature_valid_mask: np.ndarray | None = None,
    zero_color_inner_radius: float = 0.,
    zero_color_outer_radius: float = 0.,
    zero_color_negative_inner_radius: float | None = None,
    zero_color_negative_outer_radius: float | None = None,
    trusted_no_contact_mask: np.ndarray | None = None,
    trusted_no_contact_confidence: float = 1.,
) -> _SlopeEvidence:
    """Combine model support with independent zero-color and no-contact priors."""
    colors=np.asarray(color_residual,np.float32)
    if colors.ndim<1 or colors.shape[-1]!=3:
        raise ValueError("color_residual 最后一维必须是 RGB")
    radii=resolve_zero_color_radii(zero_color_inner_radius, zero_color_outer_radius,
                                    zero_color_negative_inner_radius, zero_color_negative_outer_radius)
    if not np.isfinite(trusted_no_contact_confidence) \
            or not 0<trusted_no_contact_confidence<=1:
        raise ValueError('trusted_no_contact_confidence must be in (0, 1]')
    valid=np.all(np.isfinite(colors),axis=-1)
    if valid_mask is not None:
        supplied=np.asarray(valid_mask,dtype=np.bool_)
        if supplied.shape!=colors.shape[:-1]:
            raise ValueError("valid_mask 尺寸与颜色残差不一致")
        valid &= supplied
    if trusted_no_contact_mask is None:
        trusted=np.zeros(colors.shape[:-1],np.bool_)
    else:
        trusted=np.asarray(trusted_no_contact_mask,np.bool_)
        if trusted.shape!=colors.shape[:-1]:
            raise ValueError("trusted_no_contact_mask 尺寸与颜色残差不一致")
        trusted &= valid
    prediction=predict_normal_model(colors,calibration,valid,st=st,
                                    curvature_per_mm=curvature_per_mm,
                                    curvature_valid_mask=curvature_valid_mask)
    model_valid=valid & prediction.supported_mask
    attenuation,zero_slope=signed_color_protection_factors(colors, *radii)
    prior_valid=valid & (zero_slope | trusted)
    equation_valid=model_valid | prior_valid
    slopes=np.where(model_valid[...,None],prediction.slopes*attenuation[...,None],0)
    slopes=np.where(prior_valid[...,None],0,slopes).astype(np.float32)
    variance = (None if prediction.variance is None else
                np.where(model_valid,prediction.variance,0).astype(np.float32))
    confidence = prediction.confidence
    if confidence is not None:
        confidence=np.where(valid & zero_slope,1.,confidence)
        confidence=np.where(trusted,np.maximum(confidence,trusted_no_contact_confidence),confidence)
        confidence=np.where(equation_valid,confidence,0).astype(np.float32)
    return _SlopeEvidence(slopes,variance,confidence,model_valid,prior_valid,equation_valid)


def lookup_slopes(
    color_residual: np.ndarray,
    calibration,
    valid_mask: np.ndarray | None = None,
    *,
    st: np.ndarray | None = None,
    curvature_per_mm: np.ndarray | None = None,
    curvature_valid_mask: np.ndarray | None = None,
    zero_color_inner_radius: float = 0.,
    zero_color_outer_radius: float = 0.,
    zero_color_negative_inner_radius: float | None = None,
    zero_color_negative_outer_radius: float | None = None,
    trusted_no_contact_mask: np.ndarray | None = None,
    trusted_no_contact_confidence: float = 1.,
) -> tuple[np.ndarray,np.ndarray | None,np.ndarray | None]:
    """Predict slopes and apply zero-color and trusted no-contact protection."""
    evidence = _lookup_slope_evidence(color_residual, calibration, valid_mask, st=st,
        curvature_per_mm=curvature_per_mm, curvature_valid_mask=curvature_valid_mask,
        zero_color_inner_radius=zero_color_inner_radius, zero_color_outer_radius=zero_color_outer_radius,
        zero_color_negative_inner_radius=zero_color_negative_inner_radius,
        zero_color_negative_outer_radius=zero_color_negative_outer_radius,
        trusted_no_contact_mask=trusted_no_contact_mask,
        trusted_no_contact_confidence=trusted_no_contact_confidence)
    return evidence.slopes, evidence.variance, evidence.confidence


def reconstruct_local_surface(
    xyz: np.ndarray,
    color_residual_grid: np.ndarray,
    calibration,
    *,
    st: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    geometry_valid_mask: np.ndarray | None = None,
    photometric_valid_mask: np.ndarray | None = None,
    zero_color_inner_radius: float = 0.,
    zero_color_outer_radius: float = 0.,
    zero_color_negative_inner_radius: float | None = None,
    zero_color_negative_outer_radius: float | None = None,
    trusted_no_contact_mask: np.ndarray | None = None,
    trusted_no_contact_confidence: float = 1.,
    displacement_zero_lambda_per_mm2: float = 0.,
    screened_poisson_lambda_per_mm2: float = 0.,
    lsmr_atol: float = 1e-7,
    lsmr_btol: float = 1e-7,
    lsmr_max_iterations: int | None = None,
    linear_solver: str = 'lsmr',
) -> LocalReconstructionResult:
    """在 GPU 上从材料网格色差求法向位移，输出主机端数组。"""
    import jax

    from utils.jax_device import enable_x64, require_gpu_device
    from utils.jax_optical_reconstruction import normal_model_parameters, reconstruct_residual_grid_jax

    points = np.asarray(xyz, np.float64)
    colors = np.asarray(color_residual_grid, np.float32)
    if points.ndim != 3 or points.shape[-1] != 3 or colors.shape != points.shape:
        raise ValueError("color_residual_grid 必须与 xyz 同为 rows x columns x 3")
    valid = np.isfinite(points).all(axis=-1)
    if valid_mask is not None:
        supplied = np.asarray(valid_mask, bool)
        if supplied.shape != valid.shape:
            raise ValueError("valid_mask 尺寸必须与 xyz 前两维一致")
        valid &= supplied
    if geometry_valid_mask is not None:
        supplied = np.asarray(geometry_valid_mask, bool)
        if supplied.shape != valid.shape:
            raise ValueError("geometry_valid_mask shape mismatch")
        valid &= supplied
    photo = valid & np.isfinite(colors).all(axis=-1)
    if photometric_valid_mask is not None:
        supplied = np.asarray(photometric_valid_mask, bool)
        if supplied.shape != valid.shape:
            raise ValueError("photometric_valid_mask shape mismatch")
        photo &= supplied
    if not photo.any():
        raise ValueError("局部重建没有有效颜色方程")
    if trusted_no_contact_mask is None:
        trusted_no_contact = np.zeros_like(photo)
    else:
        trusted_no_contact = np.asarray(trusted_no_contact_mask, bool)
        if trusted_no_contact.shape != valid.shape:
            raise ValueError("trusted_no_contact_mask 尺寸与 xyz 前两维不一致")
        trusted_no_contact = trusted_no_contact & photo
    if not np.isfinite(displacement_zero_lambda_per_mm2) or displacement_zero_lambda_per_mm2 < 0:
        raise ValueError("displacement_zero_lambda_per_mm2 必须为非负有限数")
    if (isinstance(screened_poisson_lambda_per_mm2, bool)
            or not np.isfinite(screened_poisson_lambda_per_mm2) or screened_poisson_lambda_per_mm2 < 0):
        raise ValueError("screened_poisson_lambda_per_mm2 必须为非负有限数")
    if not np.isfinite(trusted_no_contact_confidence) or not 0 < trusted_no_contact_confidence <= 1:
        raise ValueError('trusted_no_contact_confidence must be in (0, 1]')
    method, parameters = normal_model_parameters(calibration)
    if method in ('mlp5', 'mlp8'):
        if st is None or np.shape(st) != (*valid.shape, 2):
            raise ValueError(f'{method} requires st with shape {(*valid.shape, 2)}')
        st = np.asarray(st, np.float32)
    else:
        st = None
    radii = resolve_zero_color_radii(
        zero_color_inner_radius, zero_color_outer_radius,
        zero_color_negative_inner_radius, zero_color_negative_outer_radius)
    device = require_gpu_device()
    with enable_x64(), jax.default_matmul_precision('highest'):
        arrays = jax.device_put((points, valid, colors, photo, st, trusted_no_contact, parameters), device)
        fields = jax.device_get(reconstruct_residual_grid_jax(
            *arrays, method=method, radii=radii, trusted_confidence=trusted_no_contact_confidence,
            no_contact_lambda=displacement_zero_lambda_per_mm2, screened_lambda=screened_poisson_lambda_per_mm2,
            atol=lsmr_atol, btol=lsmr_btol, max_iterations=lsmr_max_iterations, linear_solver=linear_solver))
    return LocalReconstructionResult.from_device_fields(fields)


def _load_reconstruction_input(path: Path, expected_metadata=None):
    """Load an NPZ and validate its geometry, paired photometry and declarations."""
    with np.load(path, allow_pickle=False) as data:
        return load_reconstruction_arrays(data, expected_metadata)


def load_reconstruction_arrays(data, expected_metadata=None, *, include_st=False):
    """Read an array mapping using the same contract as an offline recon input."""
    import json
    from utils.surface_sampling import sample_linear_rgb_to_surface
    from utils.surface_coordinates import COORDINATE_KIND, FRAME_CONVENTION
    metadata=json.loads(str(data['metadata'])) if 'metadata' in data else {}
    if RGB_RESIDUAL_ALIGNMENT_KEY in data:
        metadata[RGB_RESIDUAL_ALIGNMENT_KEY] = str(data[RGB_RESIDUAL_ALIGNMENT_KEY])
    residual_alignment(metadata)
    if expected_metadata is not None:
        residual_alignment(expected_metadata)
    transfer = str(data['rgb_transfer_function']) if 'rgb_transfer_function' in data else metadata.get('rgb_transfer_function')
    declarations=('coordinate_kind','coordinate_chart_id','domain_kind','frame_convention','residual_domain','color_space')
    actual={key: str(data[key]) if key in data else metadata.get(key) for key in declarations}
    new_path=actual['coordinate_kind']==COORDINATE_KIND
    if new_path and actual['domain_kind'] != DOMAIN_KIND:
        raise ValueError('Input predates black-frame reconstruction domains; rerun prepare, samples and fit')
    if expected_metadata is not None:
        expected=dict(expected_metadata)
        if new_path or expected.get('coordinate_kind')==COORDINATE_KIND:
            for key in declarations:
                if actual[key] is None or expected.get(key) is None or actual[key]!=expected[key]:
                    raise ValueError(f'Normal model/input declaration mismatch: {key}')
        if (new_path or expected.get('coordinate_kind') == COORDINATE_KIND
                or 'contact_offset_mm' in expected or 'contact_offset_mm' in data):
            actual_offset = data.get('contact_offset_mm', metadata.get('contact_offset_mm'))
            expected_offset = expected.get('contact_offset_mm')
            try:
                offsets = np.asarray([actual_offset, expected_offset], np.float64)
            except (TypeError, ValueError):
                raise ValueError('Normal model/input requires contact_offset_mm; rerun calibration') from None
            if (offsets.shape != (2,) or not np.isfinite(offsets).all()
                    or not np.isclose(offsets[0], offsets[1], rtol=0, atol=1e-9)):
                raise ValueError('Normal model/input contact_offset_mm mismatch; rerun calibration')
    if new_path and (actual['frame_convention']!=FRAME_CONVENTION
                     or actual['residual_domain']!='material_grid' or actual['color_space']!='linear_rgb'):
        raise ValueError('New coordinate input requires shared frames and material-grid linear RGB')
    xyz=np.asarray(data['xyz'],np.float64)
    shape=xyz.shape[:2]
    if xyz.ndim!=3 or xyz.shape[-1]!=3:
        raise ValueError('xyz must be rows x columns x 3')
    geometry=np.isfinite(xyz).all(axis=-1)
    for key in ('geometry_valid_mask','valid_mask'):
        if key in data:
            mask=np.asarray(data[key],bool)
            if mask.shape!=shape:
                raise ValueError(f'{key} shape mismatch')
            geometry &= mask
    if 'geometry_stage' in data and str(data['geometry_stage'])!='final':
        raise ValueError('Preview geometry cannot be used for local reconstruction')
    if new_path and ('color_residual_grid' in data or 'observed_color_grid' in data) and 'photometric_valid_mask' not in data:
        raise ValueError('Material-grid colors require photometric_valid_mask')
    if expected_metadata is not None and 'background_model' in expected_metadata and 'color_residual_grid' not in data:
        raise ValueError('A learned-background LUT requires a material-grid residual from its paired Background')
    if 'color_residual_grid' in data:
        colors=np.asarray(data['color_residual_grid'],np.float32)
        photo=np.isfinite(colors).all(axis=-1)
    elif 'observed_color_grid' in data and 'reference_color_grid' in data:
        colors,photo=signed_color_difference(data['observed_color_grid'],data['reference_color_grid'])
    elif 'residual_linear_rgb' in data:
        if new_path:
            raise ValueError('Precomputed residuals for reference_arclength must be material-grid color_residual_grid')
        sampled=sample_linear_rgb_to_surface(data['residual_linear_rgb'],data['uv'],
                    data['residual_valid'] if 'residual_valid' in data else None)
        colors,photo=sampled.values,sampled.valid
    else:
        if 'uv' not in data:
            raise ValueError('Image colors require current uv')
        if new_path:
            if 'reference_uv' not in data or 'reference_st' not in data or 'st' not in data:
                raise ValueError('Independent reference sampling requires reference_uv, reference_st and st')
            native_key='material_coordinates' if 'material_coordinates' in data else 'coordinates'
            reference_key='reference_material_coordinates' if 'reference_material_coordinates' in data else 'reference_coordinates'
            if (native_key not in data or reference_key not in data
                    or data[native_key].shape!=data[reference_key].shape
                    or not np.allclose(data[native_key],data[reference_key],rtol=0,atol=1e-6)
                    or data['st'].shape!=data['reference_st'].shape
                    or not np.allclose(data['st'],data['reference_st'],rtol=0,atol=1e-7)):
                raise ValueError('Reference/current material identities differ')
        ref_uv=data['reference_uv'] if 'reference_uv' in data else data['uv']

        def source_valid(prefix, image):
            valid=np.isfinite(image).all(axis=-1)
            def mask_field(key):
                mask=np.asarray(data[key],bool)
                if mask.shape!=valid.shape:
                    raise ValueError(f'{key} shape differs from source image')
                return mask
            # Explicit source masks can be provided for already-linear images.
            source_key=prefix+'source_valid_mask'
            surface_key='surface_mask' if prefix=='observed_' else 'reference_surface_mask'
            marker_key='marker_image_mask' if prefix=='observed_' else 'reference_marker_image_mask'
            if source_key in data:
                valid &= mask_field(source_key)
            elif new_path:
                if surface_key not in data or marker_key not in data:
                    raise ValueError(f'Image sampling requires {surface_key} and {marker_key}')
                valid &= mask_field(surface_key) & ~mask_field(marker_key)
            valid &= np.all(image<1,axis=-1)
            if prefix=='observed_' and 'residual_valid' in data:
                valid &= mask_field('residual_valid')
            return valid

        if any(key in data for key in (
                'observed_linear_rgb', 'reference_linear_rgb',
                'observed_bgr', 'reference_bgr')):
            if 'observed_bgr' in data or 'reference_bgr' in data:
                if transfer is not None:
                    require_camera_rgb_transfer({'rgb_transfer_function': transfer}, '输入图像')
                if expected_metadata is not None:
                    require_camera_rgb_transfer(expected_metadata, 'Normal model')
                transfer = CAMERA_RGB_TRANSFER_FUNCTION
            observed = cached_linear_rgb(data, 'observed')
            reference = cached_linear_rgb(data, 'reference')
            current_valid=source_valid('observed_',observed)
            ref_valid=source_valid('reference_',reference)
        else:
            raise ValueError('Input needs material-grid colors/residuals or both observed/reference images')
        current=sample_linear_rgb_to_surface(observed,data['uv'],current_valid)
        background=sample_linear_rgb_to_surface(reference,ref_uv,ref_valid)
        colors,photo=signed_color_difference(current.values,background.values,current.valid & background.valid)
    if expected_metadata is not None and transfer != expected_metadata.get('rgb_transfer_function'):
        raise ValueError('Normal model/input declaration mismatch: rgb_transfer_function')
    if colors.shape!=xyz.shape or photo.shape!=shape:
        raise ValueError('Material-grid colors and geometry shapes differ')
    if 'photometric_valid_mask' in data:
        mask=np.asarray(data['photometric_valid_mask'],bool)
        if mask.shape!=shape:
            raise ValueError('photometric_valid_mask shape mismatch')
        photo &= mask
    photo &= geometry
    trusted=np.asarray(data['trusted_no_contact_mask'],bool) if 'trusted_no_contact_mask' in data else None
    if trusted is not None:
        if trusted.shape!=shape:
            raise ValueError('trusted_no_contact_mask shape mismatch')
        trusted &= photo
    if include_st:
        st = np.asarray(data['st']) if 'st' in data else None
        return xyz,colors,geometry,photo,trusted,st
    return xyz,colors,geometry,photo,trusted


def reconstruct_from_input(data, calibration, settings, *,
                           experimental_contact_offset_mm: float | None = None) -> LocalReconstructionResult:
    """Shared inference policy for image pipelines and preassembled NPZ inputs."""
    expected_metadata = calibration.metadata
    if experimental_contact_offset_mm is not None:
        expected_metadata = dict(expected_metadata, contact_offset_mm=experimental_contact_offset_mm)
    xyz, colors, valid, photo, trusted, st = load_reconstruction_arrays(
        data, expected_metadata, include_st=True)
    result = reconstruct_local_surface(
        xyz, colors, calibration, st=st, valid_mask=valid, photometric_valid_mask=photo,
        zero_color_inner_radius=settings.zero_color_inner_radius,
        zero_color_outer_radius=settings.zero_color_outer_radius,
        zero_color_negative_inner_radius=settings.zero_color_negative_inner_radius,
        zero_color_negative_outer_radius=settings.zero_color_negative_outer_radius,
        trusted_no_contact_mask=trusted if settings.no_contact_constraints_enabled else None,
        trusted_no_contact_confidence=settings.trusted_no_contact_confidence,
        displacement_zero_lambda_per_mm2=(settings.displacement_zero_lambda_per_mm2
                                         if settings.no_contact_constraints_enabled else 0.),
        screened_poisson_lambda_per_mm2=float(getattr(settings, 'screened_poisson_lambda_per_mm2', 0.0)),
        lsmr_atol=settings.lsmr_atol, lsmr_btol=settings.lsmr_btol,
        lsmr_max_iterations=settings.lsmr_max_iterations, linear_solver=getattr(settings, 'linear_solver', 'lsmr'))
    if 'contact_offset_mm' in expected_metadata:
        result = replace(result, contact_offset_mm=float(expected_metadata['contact_offset_mm']))
    if 'extrapolated_mask' in data:
        extrapolated = np.asarray(data['extrapolated_mask'], bool)
        if extrapolated.shape != valid.shape:
            raise ValueError('extrapolated_mask shape differs from the reconstruction grid')
        result = replace(result, extrapolated_mask=extrapolated & result.valid_mask)
    result = replace(result, domain_kind=calibration.metadata.get('domain_kind'),
                     rgb_residual_alignment=residual_alignment(calibration.metadata))
    return result


def save_reconstruction_result(
    result: LocalReconstructionResult, output: str | Path, *,
    preview_output: str | Path | None = None, show: bool = False,
    compressed: bool = True,
) -> Path:
    """Save a local-result NPZ and optionally export or display its scientific figure."""
    output = result.save(output, compressed=compressed)
    print(f"局部重建完成: {output}；unknown={int(np.count_nonzero(~result.boundary_mask & result.valid_mask))} "
          f"iterations={result.solver_iterations} residual={result.solver_residual_norm:.6g}")
    if preview_output is not None or show:
        from reconstruction.viewer import view_reconstruction
        view_reconstruction(output, image_output=preview_output, show=show)
    return output
