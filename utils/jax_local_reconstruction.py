"""实时局部形变重建的 JAX/GPU 频域预条件与矩阵自由求解核心。"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from utils.color_protection import resolve_zero_color_radii, signed_color_protection_factors
from utils.surface_geometry import physical_disk_kernel

Array=jax.Array


def classify_trusted_no_contact_jax(
    color_residual: Array,
    valid_mask: Array,
    baseline_center: Array,
    baseline_channel_scale: Array,
    baseline_valid_mask: Array,
    *,
    trusted_score_threshold: float,
    contact_guard_score_threshold: float,
    contact_guard_radius_mm: float = 0.0,
    surface_edge_margin_mm: float = 0.0,
    grid_spacing_mm: tuple[float, float] | None = None,
    boundary_valid_mask: Array | None = None,
) -> tuple[Array,Array]:
    """JAX 版保守可信无接触分类（按三维网格物理步长执行各向同性毫米圆盘收缩/膨胀）。"""
    colors=jnp.asarray(color_residual,jnp.float32)
    input_valid=jnp.asarray(valid_mask,jnp.bool_)
    center=jnp.asarray(baseline_center,jnp.float32)
    scale=jnp.asarray(baseline_channel_scale,jnp.float32)
    score=jnp.sqrt(jnp.sum(((colors-center)/scale)**2,axis=-1))
    input_valid=input_valid&jnp.isfinite(score)
    usable=input_valid&jnp.asarray(baseline_valid_mask,jnp.bool_)
    if (surface_edge_margin_mm>0 or contact_guard_radius_mm>0) and grid_spacing_mm is None:
        raise ValueError("启用毫米级边界或保护带时必须提供 grid_spacing_mm")
    if surface_edge_margin_mm>0:
        edge_source=(usable if boundary_valid_mask is None else
                     jnp.asarray(boundary_valid_mask,jnp.bool_))
        kernel=jnp.asarray(
            physical_disk_kernel(surface_edge_margin_mm,grid_spacing_mm),jnp.float32)
        ry,rx=kernel.shape[0]//2,kernel.shape[1]//2
        invalid_padded=jnp.pad(~edge_source,((ry,ry),(rx,rx)),constant_values=True).astype(jnp.float32)
        invalid_count=jax.lax.conv_general_dilated(
            invalid_padded[None,None],kernel[None,None],(1,1),"VALID")[0,0]
        usable=usable&(invalid_count<0.5)
    guarded=input_valid&(score>=contact_guard_score_threshold)
    if contact_guard_radius_mm>0:
        kernel=jnp.asarray(
            physical_disk_kernel(contact_guard_radius_mm,grid_spacing_mm),jnp.float32)
        ry,rx=kernel.shape[0]//2,kernel.shape[1]//2
        guard_count=jax.lax.conv_general_dilated(
            guarded.astype(jnp.float32)[None,None],kernel[None,None],
            (1,1),((ry,ry),(rx,rx)))[0,0]
        guarded=guard_count>0.5
    trusted=(usable&(score<=trusted_score_threshold)&~guarded)
    return trusted,jnp.where(input_valid,score,0)


def _dst1_jax(values: Array,axis: int) -> Array:
    """未归一化 DST-I；用于规则网格零 Dirichlet Poisson 求解。"""
    count=values.shape[axis]
    zero_shape=list(values.shape)
    zero_shape[axis]=1
    zero=jnp.zeros(zero_shape,values.dtype)
    extension=jnp.concatenate(
        [zero,values,zero,-jnp.flip(values,axis=axis)],axis=axis)
    transformed=-jnp.fft.fft(extension,axis=axis).imag
    selection=[slice(None)]*values.ndim
    selection[axis]=slice(1,count+1)
    return transformed[tuple(selection)]


def _poisson_integrate_gradient_jax(
    coordinate_gradient: Array,
    valid_mask: Array,
) -> Array:
    """以一次频域 Poisson 解积分规则网格上的坐标梯度。"""
    gradient=jnp.asarray(coordinate_gradient,jnp.float32)
    valid=jnp.asarray(valid_mask,jnp.bool_)
    # 曲面几何的中心差分在最外圈无效；将最近的内部梯度外推到边界，
    # 避免零填充把真实接触形变错误地拉平。
    gradient=gradient.at[0].set(gradient[1])
    gradient=gradient.at[-1].set(gradient[-2])
    gradient=gradient.at[:,0].set(gradient[:,1])
    gradient=gradient.at[:,-1].set(gradient[:,-2])
    horizontal_valid=valid[:,:-1]&valid[:,1:]
    vertical_valid=valid[:-1]&valid[1:]
    horizontal=jnp.where(
        horizontal_valid,.5*(gradient[:,:-1,0]+gradient[:,1:,0]),0)
    vertical=jnp.where(
        vertical_valid,.5*(gradient[:-1,:,1]+gradient[1:,:,1]),0)
    # 对 min ||D d-g||² 的零 Dirichlet 正规方程：
    # (4I-neighbours)d = Dᵀg。
    rhs=(horizontal[1:-1,:-1]-horizontal[1:-1,1:]
         +vertical[:-1,1:-1]-vertical[1:,1:-1])
    rows,columns=rhs.shape
    row_frequency=jnp.arange(1,rows+1,dtype=rhs.dtype)[:,None]
    column_frequency=jnp.arange(1,columns+1,dtype=rhs.dtype)[None,:]
    eigenvalues=(4
                 -2*jnp.cos(jnp.pi*row_frequency/(rows+1))
                 -2*jnp.cos(jnp.pi*column_frequency/(columns+1)))
    transformed=_dst1_jax(_dst1_jax(rhs,0),1)/eigenvalues
    interior=_dst1_jax(_dst1_jax(transformed,0),1)/(
        4*(rows+1)*(columns+1))
    return jnp.pad(interior,((1,1),(1,1)))


def _spectral_initial_displacement_jax(
    slopes: Array,
    gamma: Array,
    k_matrix: Array,
    valid_mask: Array,
    *,
    iterations: int,
) -> Array:
    """用曲率固定点修正的频域 Poisson 积分生成当前帧初值。"""
    determinant=(k_matrix[...,0,0]*k_matrix[...,1,1]
                 -k_matrix[...,0,1]*k_matrix[...,1,0])
    invertible=jnp.abs(determinant)>1e-8
    safe_determinant=jnp.where(invertible,determinant,1)

    def update(_,displacement):
        corrected=slopes-gamma*displacement[...,None]
        coordinate_gradient=jnp.stack([
            (k_matrix[...,1,1]*corrected[...,0]
             -k_matrix[...,0,1]*corrected[...,1])/safe_determinant,
            (-k_matrix[...,1,0]*corrected[...,0]
             +k_matrix[...,0,0]*corrected[...,1])/safe_determinant,
        ],axis=-1)
        coordinate_gradient=jnp.where(
            invertible[...,None],coordinate_gradient,0)
        return _poisson_integrate_gradient_jax(
            coordinate_gradient,valid_mask)

    return jax.lax.fori_loop(
        0,iterations,update,jnp.zeros(slopes.shape[:2],slopes.dtype))


def _solve_shifted_poisson_dst_jax(
    rhs: Array,
    horizontal_scale: Array,
    vertical_scale: Array,
    diagonal_shift: Array,
) -> Array:
    """DST-I 直接求解各向异性零 Dirichlet Poisson 系统。"""
    rows,columns=rhs.shape[-2:]
    row_frequency=jnp.arange(1,rows+1,dtype=rhs.dtype)[:,None]
    column_frequency=jnp.arange(1,columns+1,dtype=rhs.dtype)[None,:]
    eigenvalues=(diagonal_shift
                 +2*vertical_scale*(
                     1-jnp.cos(jnp.pi*row_frequency/(rows+1)))
                 +2*horizontal_scale*(
                     1-jnp.cos(jnp.pi*column_frequency/(columns+1))))
    transformed=_dst1_jax(_dst1_jax(rhs,-2),-1)/jnp.maximum(
        eigenvalues,jnp.asarray(1e-12,rhs.dtype))
    return _dst1_jax(_dst1_jax(transformed,-2),-1)/(
        4*(rows+1)*(columns+1))


def matrix_free_spectral_pcg_jax(
    matvec: Callable[[Array],Array],
    rmatvec: Callable[[Array],Array],
    target: Array,
    initial: Array,
    active_mask: Array,
    horizontal_scale: Array,
    vertical_scale: Array,
    diagonal_shift: Array,
    *,
    atol: float,
    btol: float,
    max_iterations: int,
) -> tuple[Array,Array,Array,Array]:
    """以四个奇偶子格频域 Poisson 逆作预条件的正规方程 PCG。"""
    rhs=rmatvec(target)

    def normal(values):
        return rmatvec(matvec(values))

    def precondition(values):
        result=jnp.zeros_like(values)
        # 中心差分的 AᵀA 分成四个步长为 2 的奇偶子格。分别做 DST
        # Poisson 直接解，能一次消除 LSMR 最慢的全局低频模态。
        groups={}
        for row_parity in (0,1):
            for column_parity in (0,1):
                selection=(slice(1+row_parity,-1,2),
                           slice(1+column_parity,-1,2))
                shape=(len(range(1+row_parity,values.shape[0]-1,2)),
                       len(range(1+column_parity,values.shape[1]-1,2)))
                if min(shape)>0:
                    groups.setdefault(shape,[]).append(selection)
        # Identical-sized parity subgrids can share batched FFTs. Odd grid
        # dimensions produce unequal subgrids, which retain their own DST
        # lengths so their Dirichlet boundaries stay at the correct indices.
        for selections in groups.values():
            rhs_batch=jnp.stack([values[selection] for selection in selections])
            solved=_solve_shifted_poisson_dst_jax(
                rhs_batch,horizontal_scale,vertical_scale,diagonal_shift)
            for index,selection in enumerate(selections):
                result=result.at[selection].set(solved[index])
        return jnp.where(active_mask,result,0)

    norm_rhs=jnp.linalg.norm(rhs)
    zero_target=norm_rhs==0
    solution=jnp.where(
        zero_target,jnp.zeros_like(initial),jnp.asarray(initial,target.dtype))
    residual=rhs-normal(solution)
    preconditioned=precondition(residual)
    direction=preconditioned
    rz=jnp.sum(residual*preconditioned)
    tolerance=jnp.maximum(
        jnp.asarray(atol,target.dtype),
        jnp.asarray(btol,target.dtype)*norm_rhs)
    epsilon=jnp.asarray(1e-20,target.dtype)
    iteration=jnp.asarray(0,jnp.int32)

    def condition(state):
        _,current_residual,_,current_rz,current_iteration=state
        return ((current_iteration<max_iterations)
                &(jnp.linalg.norm(current_residual)>tolerance)
                &jnp.isfinite(current_rz)&(current_rz>epsilon))

    def advance(state):
        current,current_residual,current_direction,current_rz,current_iteration=state
        product=normal(current_direction)
        denominator=jnp.sum(current_direction*product)
        alpha=current_rz/jnp.maximum(denominator,epsilon)
        current=current+alpha*current_direction
        current_residual=current_residual-alpha*product
        current_preconditioned=precondition(current_residual)
        next_rz=jnp.sum(current_residual*current_preconditioned)
        beta=next_rz/jnp.maximum(current_rz,epsilon)
        current_direction=current_preconditioned+beta*current_direction
        return (current,current_residual,current_direction,next_rz,
                current_iteration+1)

    solution,residual,_,rz,iteration=jax.lax.while_loop(
        condition,advance,(solution,residual,direction,rz,iteration))
    converged=jnp.linalg.norm(residual)<=tolerance
    istop=jnp.where(converged,1,7).astype(jnp.int32)
    primal_residual=jnp.linalg.norm(target-matvec(solution))
    solution=jnp.where(zero_target,jnp.zeros_like(solution),solution)
    return solution,istop,iteration,primal_residual


def lookup_slopes_jax(
    color_residual: Array,
    slopes_lut: Array,
    variances_lut: Array,
    color_min: Array,
    color_max: Array,
    sigma_ref2: float,
    valid_mask: Array,
    *,
    zero_color_inner_radius: float = 0.,
    zero_color_outer_radius: float = 0.,
    zero_color_negative_inner_radius: float | None = None,
    zero_color_negative_outer_radius: float | None = None,
    trusted_no_contact_mask: Array | None = None,
    trusted_no_contact_confidence: float = 1.,
) -> tuple[Array,Array,Array]:
    """查询 LUT；零坡度保护内区使用零坡度、置信度 1 的无接触先验。"""
    colors=jnp.asarray(color_residual,jnp.float32)
    valid=(jnp.asarray(valid_mask,jnp.bool_)
           &jnp.all(jnp.isfinite(colors),axis=-1))
    trusted=(jnp.zeros(valid.shape,jnp.bool_)
             if trusted_no_contact_mask is None else
             jnp.asarray(trusted_no_contact_mask,jnp.bool_)&valid)
    size=slopes_lut.shape[0]
    normalized=jnp.clip((colors-color_min)/(color_max-color_min),0,1)
    coordinate=normalized*(size-1)
    lower=jnp.floor(coordinate).astype(jnp.int32)
    upper=jnp.minimum(lower+1,size-1)
    fraction=coordinate-lower
    slopes=jnp.zeros((*colors.shape[:-1],2),jnp.float32)
    corners=[]
    for red in (0,1):
        ir=jnp.where(red,upper[...,0],lower[...,0])
        wr=jnp.where(red,fraction[...,0],1-fraction[...,0])
        for green in (0,1):
            ig=jnp.where(green,upper[...,1],lower[...,1])
            wg=jnp.where(green,fraction[...,1],1-fraction[...,1])
            for blue in (0,1):
                ib=jnp.where(blue,upper[...,2],lower[...,2])
                wb=jnp.where(blue,fraction[...,2],1-fraction[...,2])
                weight=wr*wg*wb
                value=slopes_lut[ir,ig,ib]
                node_variance=variances_lut[ir,ig,ib]
                corners.append((weight,value,node_variance))
                slopes=slopes+weight[...,None]*value
    variance=jnp.zeros(colors.shape[:-1],jnp.float32)
    for weight,value,node_variance in corners:
        variance=variance+weight*(
            node_variance+jnp.sum((value-slopes)**2,axis=-1))
    confidence=1/(1+variance/jnp.asarray(sigma_ref2,jnp.float32))
    radii=resolve_zero_color_radii(zero_color_inner_radius, zero_color_outer_radius,
                                    zero_color_negative_inner_radius, zero_color_negative_outer_radius)
    attenuation,zero_slope=signed_color_protection_factors(colors, *radii, array_module=jnp)
    slopes=slopes*attenuation[...,None]
    confidence=jnp.where(valid & zero_slope,1.,confidence)
    slopes=jnp.where(trusted[...,None],0,slopes)
    confidence=jnp.where(
        trusted,jnp.maximum(confidence,trusted_no_contact_confidence),confidence)
    return (
        jnp.where(valid[...,None],slopes,0),
        jnp.where(valid,variance,0),
        jnp.where(valid,confidence,0),
    )


def _surface_geometry_jax(
    xyz: Array,valid_mask: Array, *, geometry_dtype: str | None = None,
) -> tuple[Array,...]:
    points=jnp.asarray(xyz)
    valid=jnp.asarray(valid_mask,jnp.bool_)&jnp.all(jnp.isfinite(points),axis=-1)
    # lax.reduce_window 的 SAME padding 会使用 min 的单位元 1，导致外圈被
    # 错误地当作内部未知量；显式补零才能与零 Dirichlet 边界一致。
    padded_valid=jnp.pad(valid.astype(jnp.uint8),((1,1),(1,1)))
    interior=jax.lax.reduce_window(
        padded_valid,jnp.uint8(1),jax.lax.min,
        (3,3),(1,1),"VALID")>0
    xu=jnp.zeros_like(points).at[1:-1,1:-1].set(
        (points[1:-1,2:]-points[1:-1,:-2])/2)
    xv=jnp.zeros_like(points).at[1:-1,1:-1].set(
        (points[2:,1:-1]-points[:-2,1:-1])/2)
    xuu=jnp.zeros_like(points).at[1:-1,1:-1].set(
        points[1:-1,2:]-2*points[1:-1,1:-1]+points[1:-1,:-2])
    xvv=jnp.zeros_like(points).at[1:-1,1:-1].set(
        points[2:,1:-1]-2*points[1:-1,1:-1]+points[:-2,1:-1])
    xuv=jnp.zeros_like(points).at[1:-1,1:-1].set(
        (points[2:,2:]-points[2:,:-2]
         -points[:-2,2:]+points[:-2,:-2])/4)
    if geometry_dtype is not None:
        dtype = jnp.dtype(geometry_dtype)
        if dtype not in (jnp.dtype('float32'), jnp.dtype('float64')):
            raise ValueError('geometry_dtype 必须是 float32 或 float64')
        if dtype == jnp.dtype('float64') and not jax.config.x64_enabled:
            raise ValueError('float64 几何计算需要启用 JAX x64')
        xu, xv, xuu, xvv, xuv = (
            values.astype(dtype) for values in (xu, xv, xuu, xvv, xuv))
    xu_norm=jnp.linalg.norm(xu,axis=-1)
    cross=jnp.cross(xu,xv); cross_norm=jnp.linalg.norm(cross,axis=-1)
    nonsingular=interior&(xu_norm>1e-9)&(cross_norm>1e-12)
    e1=xu/jnp.maximum(xu_norm[...,None],1e-12)
    normal=cross/jnp.maximum(cross_norm[...,None],1e-12)
    e2=jnp.cross(normal,e1)
    reverse=jnp.sum(e2*xv,axis=-1)<0
    e2=jnp.where(reverse[...,None],-e2,e2)
    normal=jnp.where(reverse[...,None],-normal,normal)
    g00=jnp.sum(xu*xu,axis=-1)
    g01=jnp.sum(xu*xv,axis=-1)
    g11=jnp.sum(xv*xv,axis=-1)
    determinant=g00*g11-g01*g01
    nonsingular=nonsingular&(determinant>1e-14)
    safe=jnp.maximum(determinant,1e-14)
    metric_inverse=jnp.stack([
        jnp.stack([g11/safe,-g01/safe],axis=-1),
        jnp.stack([-g01/safe,g00/safe],axis=-1)],axis=-2)
    second=jnp.stack([
        jnp.stack([jnp.sum(normal*xuu,axis=-1),
                   jnp.sum(normal*xuv,axis=-1)],axis=-1),
        jnp.stack([jnp.sum(normal*xuv,axis=-1),
                   jnp.sum(normal*xvv,axis=-1)],axis=-1)],axis=-2)
    jacobian=jnp.stack([xu,xv],axis=-1)
    frame=jnp.stack([e1,e2],axis=-1)
    k_matrix=jnp.einsum(
        "...ca,...cb,...bd->...ad",frame,jacobian,metric_inverse)
    return (valid,nonsingular,interior,normal,frame,jacobian,
            metric_inverse,second,k_matrix,jnp.sqrt(jnp.maximum(determinant,0)))


def _sym_ortho_jax(a: Array,b: Array) -> tuple[Array,Array,Array]:
    """数值稳定的对称 Givens 旋转。"""
    def b_zero(_):
        return jnp.sign(a),jnp.zeros_like(a),jnp.abs(a)

    def b_nonzero(_):
        def a_zero(__):
            return jnp.zeros_like(a),jnp.sign(b),jnp.abs(b)

        def both_nonzero(__):
            def b_larger(___):
                tau=a/b
                sine=jnp.sign(b)/jnp.sqrt(1+tau*tau)
                return sine*tau,sine,b/sine

            def a_larger(___):
                tau=b/a
                cosine=jnp.sign(a)/jnp.sqrt(1+tau*tau)
                return cosine,cosine*tau,a/cosine

            return jax.lax.cond(
                jnp.abs(b)>jnp.abs(a),b_larger,a_larger,operand=None)

        return jax.lax.cond(a==0,a_zero,both_nonzero,operand=None)

    return jax.lax.cond(b==0,b_zero,b_nonzero,operand=None)


class _LsmrState(NamedTuple):
    u: Array
    v: Array
    x: Array
    alpha: Array
    beta: Array
    iteration: Array
    zetabar: Array
    alphabar: Array
    rho: Array
    rhobar: Array
    cbar: Array
    sbar: Array
    h: Array
    hbar: Array
    betadd: Array
    betad: Array
    rhodold: Array
    tautildeold: Array
    thetatilde: Array
    zeta: Array
    d: Array
    norm_a2: Array
    max_rbar: Array
    min_rbar: Array
    norm_a: Array
    condition_a: Array
    norm_x: Array
    norm_r: Array
    norm_ar: Array
    istop: Array


def matrix_free_lsmr_jax(
    matvec: Callable[[Array],Array],
    rmatvec: Callable[[Array],Array],
    target: Array,
    initial: Array,
    *,
    atol: float,
    btol: float,
    max_iterations: int,
    condition_limit: float = 1e8,
) -> tuple[Array,Array,Array,Array]:
    """JAX 版 LSMR；只依赖 A(x)/Aᵀ(y)，支持设备端热启动。"""
    x=jnp.asarray(initial,target.dtype)
    norm_b=jnp.linalg.norm(target)
    u=target-matvec(x)
    beta=jnp.linalg.norm(u)
    u=jnp.where(beta>0,u/beta,jnp.zeros_like(u))
    v=rmatvec(u)
    alpha=jnp.linalg.norm(v)
    v=jnp.where(alpha>0,v/alpha,jnp.zeros_like(v))
    one=jnp.asarray(1.,target.dtype)
    zero=jnp.asarray(0.,target.dtype)
    state=_LsmrState(
        u=u,v=v,x=x,alpha=alpha,beta=beta,
        iteration=jnp.asarray(0,jnp.int32),zetabar=alpha*beta,
        alphabar=alpha,rho=one,rhobar=one,cbar=one,sbar=zero,
        h=v,hbar=jnp.zeros_like(x),betadd=beta,betad=zero,
        rhodold=one,tautildeold=zero,thetatilde=zero,zeta=zero,d=zero,
        norm_a2=alpha*alpha,max_rbar=zero,
        min_rbar=jnp.asarray(1e100 if target.dtype==jnp.float64 else 1e30,target.dtype),norm_a=alpha,
        condition_a=one,norm_x=zero,norm_r=beta,norm_ar=alpha*beta,
        istop=jnp.asarray(0,jnp.int32))
    ctol=(0. if condition_limit<=0 else 1/condition_limit)

    def condition(current: _LsmrState) -> Array:
        return ((current.iteration<max_iterations)&(current.istop==0)
                &(norm_b>0)&(current.norm_ar>0))

    def iteration(current: _LsmrState) -> _LsmrState:
        number=current.iteration+1
        raw_u=matvec(current.v)-current.alpha*current.u
        beta_new=jnp.linalg.norm(raw_u)
        u_new=jnp.where(beta_new>0,raw_u/beta_new,raw_u)
        raw_v=rmatvec(u_new)-beta_new*current.v
        next_alpha=jnp.linalg.norm(raw_v)
        alpha_new=jnp.where(beta_new>0,next_alpha,current.alpha)
        v_new=jnp.where(
            beta_new>0,
            jnp.where(next_alpha>0,raw_v/next_alpha,raw_v),
            current.v)

        chat,shat,alphahat=_sym_ortho_jax(current.alphabar,zero)
        rho_old=current.rho
        cosine,sine,rho_new=_sym_ortho_jax(alphahat,beta_new)
        theta_new=sine*alpha_new
        alphabar_new=cosine*alpha_new
        rhobar_old=current.rhobar
        zeta_old=current.zeta
        theta_bar=current.sbar*rho_new
        rho_temp=current.cbar*rho_new
        cbar_new,sbar_new,rhobar_new=_sym_ortho_jax(
            current.cbar*rho_new,theta_new)
        zeta_new=cbar_new*current.zetabar
        zetabar_new=-sbar_new*current.zetabar
        hbar_new=(current.hbar*(-theta_bar*rho_new/(rho_old*rhobar_old))
                  +current.h)
        x_new=current.x+(zeta_new/(rho_new*rhobar_new))*hbar_new
        h_new=current.h*(-theta_new/rho_new)+v_new

        beta_acute=chat*current.betadd
        beta_check=-shat*current.betadd
        beta_hat=cosine*beta_acute
        betadd_new=-sine*beta_acute
        theta_tilde_old=current.thetatilde
        ctilde_old,stilde_old,rhotilde_old=_sym_ortho_jax(
            current.rhodold,theta_bar)
        theta_tilde_new=stilde_old*rhobar_new
        rhodold_new=ctilde_old*rhobar_new
        betad_new=-stilde_old*current.betad+ctilde_old*beta_hat
        tautilde_old_new=(zeta_old-theta_tilde_old*current.tautildeold)/rhotilde_old
        tau_d=(zeta_new-theta_tilde_new*tautilde_old_new)/rhodold_new
        d_new=current.d+beta_check*beta_check
        norm_r_new=jnp.sqrt(
            d_new+(betad_new-tau_d)**2+betadd_new*betadd_new)
        norm_a2_mid=current.norm_a2+beta_new*beta_new
        norm_a_new=jnp.sqrt(norm_a2_mid)
        norm_a2_new=norm_a2_mid+alpha_new*alpha_new
        max_rbar_new=jnp.maximum(current.max_rbar,rhobar_old)
        min_rbar_new=jnp.where(
            number>1,jnp.minimum(current.min_rbar,rhobar_old),current.min_rbar)
        condition_a_new=(
            jnp.maximum(max_rbar_new,rho_temp)
            /jnp.minimum(min_rbar_new,rho_temp))
        norm_ar_new=jnp.abs(zetabar_new)
        norm_x_new=jnp.linalg.norm(x_new)
        test1=norm_r_new/norm_b
        test2=jnp.where(
            norm_a_new*norm_r_new>0,
            norm_ar_new/(norm_a_new*norm_r_new),jnp.inf)
        test3=1/condition_a_new
        scaled=test1/(1+norm_a_new*norm_x_new/norm_b)
        relative_tolerance=(
            btol+atol*norm_a_new*norm_x_new/norm_b)
        stop=jnp.asarray(0,jnp.int32)
        stop=jnp.where(number>=max_iterations,7,stop)
        stop=jnp.where(1+test3<=1,6,stop)
        stop=jnp.where(1+test2<=1,5,stop)
        stop=jnp.where(1+scaled<=1,4,stop)
        stop=jnp.where(test3<=ctol,3,stop)
        stop=jnp.where(test2<=atol,2,stop)
        stop=jnp.where(test1<=relative_tolerance,1,stop)
        return _LsmrState(
            u_new,v_new,x_new,alpha_new,beta_new,number,zetabar_new,
            alphabar_new,rho_new,rhobar_new,cbar_new,sbar_new,h_new,hbar_new,
            betadd_new,betad_new,rhodold_new,tautilde_old_new,
            theta_tilde_new,zeta_new,d_new,norm_a2_new,max_rbar_new,
            min_rbar_new,norm_a_new,condition_a_new,norm_x_new,norm_r_new,
            norm_ar_new,stop)

    result=jax.lax.while_loop(condition,iteration,state)
    solution=jnp.where(norm_b>0,result.x,jnp.zeros_like(result.x))
    return solution,result.istop,result.iteration,result.norm_r


def reconstruct_local_surface_jax(
    xyz: Array,
    color_residual_grid: Array,
    slopes_lut: Array,
    variances_lut: Array,
    color_min: Array,
    color_max: Array,
    sigma_ref2: float,
    valid_mask: Array,
    previous_displacement: Array,
    *,
    zero_color_inner_radius: float = 0.,
    zero_color_outer_radius: float = 0.,
    zero_color_negative_inner_radius: float | None = None,
    zero_color_negative_outer_radius: float | None = None,
    trusted_no_contact_mask: Array | None = None,
    trusted_no_contact_confidence: float = 1.,
    displacement_zero_lambda_per_mm2: float = 0.,
    screened_poisson_lambda_per_mm2: float = 0.,
    lsmr_atol: float = 1e-4,
    lsmr_btol: float = 1e-4,
    lsmr_max_iterations: int | None = None,
    spectral_initialization_iterations: int = 0,
    linear_solver: str = "lsmr",
) -> tuple[Array,...]:
    """频域冷启动/上一帧优选后求解等权颜色方程；置信度仅供诊断。"""
    points=jnp.asarray(xyz,jnp.float32)
    colors=jnp.asarray(color_residual_grid,jnp.float32)
    valid=(jnp.asarray(valid_mask,jnp.bool_)
           &jnp.all(jnp.isfinite(points),axis=-1)
           &jnp.all(jnp.isfinite(colors),axis=-1))
    trusted_no_contact=(jnp.zeros(valid.shape,jnp.bool_)
                        if trusted_no_contact_mask is None else
                        jnp.asarray(trusted_no_contact_mask,jnp.bool_)&valid)
    slopes,_,confidence=lookup_slopes_jax(
        colors,slopes_lut,variances_lut,color_min,color_max,sigma_ref2,
        valid,
        zero_color_inner_radius=zero_color_inner_radius,
        zero_color_outer_radius=zero_color_outer_radius,
        zero_color_negative_inner_radius=zero_color_negative_inner_radius,
        zero_color_negative_outer_radius=zero_color_negative_outer_radius,
        trusted_no_contact_mask=trusted_no_contact,
        trusted_no_contact_confidence=trusted_no_contact_confidence)
    (valid,geometry_valid,interior,normal,frame,jacobian,metric_inverse,
     second,k_matrix,area)=_surface_geometry_jax(points,valid)
    tangent=jnp.einsum("...ca,...a->...c",frame,slopes)
    parameter=jnp.einsum(
        "...ab,...cb,...c->...a",metric_inverse,jacobian,tangent)
    shape_parameter=jnp.einsum("...ab,...b->...a",second,parameter)
    curvature=jnp.einsum(
        "...ca,...ab,...b->...c",jacobian,metric_inverse,shape_parameter)
    gamma=jnp.einsum("...ca,...c->...a",frame,curvature)
    equation_mask=geometry_valid
    active_mask=interior
    effective_lambda=(
        jnp.maximum(jnp.asarray(screened_poisson_lambda_per_mm2,points.dtype),0)
        +jnp.where(
            trusted_no_contact,
            jnp.maximum(jnp.asarray(displacement_zero_lambda_per_mm2,points.dtype),0),
            0))
    zero_displacement_scale=jnp.where(active_mask,jnp.sqrt(effective_lambda),0)
    closure_coefficients=[]
    for parity_i in (0,1):
        for parity_j in (0,1):
            row_indices=[
                index for index in range(1,points.shape[0]-1)
                if index%2==parity_i]
            column_indices=[
                index for index in range(1,points.shape[1]-1)
                if index%2==parity_j]
            coefficient=jnp.zeros(points.shape[:2],points.dtype)
            if len(row_indices)>=2 and len(column_indices)>=2:
                i0,i1=row_indices[:2]; j0,j1=column_indices[:2]
                wi=((i1)/(i1-i0),(-i0)/(i1-i0))
                wj=((j1)/(j1-j0),(-j0)/(j1-j0))
                for ai,i in enumerate((i0,i1)):
                    for aj,j in enumerate((j0,j1)):
                        coefficient=coefficient.at[i,j].set(wi[ai]*wj[aj])
            elif row_indices and column_indices:
                coefficient=coefficient.at[
                    row_indices[0],column_indices[0]].set(1)
            closure_coefficients.append(coefficient)
    closure_coefficients=jnp.stack(closure_coefficients)

    def neighbors(values: Array) -> tuple[Array,Array,Array,Array]:
        right=jnp.pad(values[:,1:],((0,0),(0,1)))
        left=jnp.pad(values[:,:-1],((0,0),(1,0)))
        down=jnp.pad(values[1:,:],((0,1),(0,0)))
        up=jnp.pad(values[:-1,:],((1,0),(0,0)))
        return right,left,down,up

    def matvec(displacement: Array) -> Array:
        active=jnp.where(active_mask,displacement,0)
        right,left,down,up=neighbors(active)
        gradient=(
            gamma*active[...,None]
            +.5*k_matrix[...,0]*(right-left)[...,None]
            +.5*k_matrix[...,1]*(down-up)[...,None])
        gradient=jnp.where(equation_mask[...,None],gradient,0)
        zero_displacement=(zero_displacement_scale*active)[...,None]
        closure_values=jnp.einsum(
            "kij,ij->k",closure_coefficients,active)
        closure_image=jnp.zeros(
            (*displacement.shape,4),displacement.dtype).at[0,0].set(
                closure_values)
        return jnp.concatenate(
            [gradient,zero_displacement,closure_image],axis=-1)

    def rmatvec(values: Array) -> Array:
        gradient_values=jnp.where(equation_mask[...,None],values[...,:2],0)
        center=jnp.sum(gradient_values*gamma,axis=-1)
        horizontal=.5*jnp.sum(gradient_values*k_matrix[...,0],axis=-1)
        vertical=.5*jnp.sum(gradient_values*k_matrix[...,1],axis=-1)
        horizontal_adjoint=(
            jnp.pad(horizontal[:,:-1],((0,0),(1,0)))
            -jnp.pad(horizontal[:,1:],((0,0),(0,1))))
        vertical_adjoint=(
            jnp.pad(vertical[:-1,:],((1,0),(0,0)))
            -jnp.pad(vertical[1:,:],((0,1),(0,0))))
        zero_adjoint=zero_displacement_scale*values[...,2]
        closure_adjoint=jnp.einsum(
            "k,kij->ij",values[0,0,3:7],closure_coefficients)
        return jnp.where(
            active_mask,center+horizontal_adjoint+vertical_adjoint
            +zero_adjoint+closure_adjoint,0)

    target=jnp.concatenate([
        jnp.where(equation_mask[...,None],slopes,0),
        jnp.zeros((*slopes.shape[:2],1),slopes.dtype),
        jnp.zeros((*slopes.shape[:2],4),slopes.dtype)],axis=-1)
    previous_initial=jnp.where(
        active_mask,jnp.asarray(previous_displacement,jnp.float32),0)
    if spectral_initialization_iterations>0:
        spectral_initial=_spectral_initial_displacement_jax(
            slopes,gamma,k_matrix,valid,
            iterations=int(spectral_initialization_iterations))
        spectral_initial=jnp.where(active_mask,spectral_initial,0)
        previous_residual=jnp.linalg.norm(target-matvec(previous_initial))
        spectral_residual=jnp.linalg.norm(target-matvec(spectral_initial))
        use_spectral=(jnp.isfinite(spectral_residual)
                      &(spectral_residual<=previous_residual))
        initial=jnp.where(use_spectral,spectral_initial,previous_initial)
    else:
        initial=previous_initial
    maximum=(max(200,4*points.shape[0]*points.shape[1])
             if lsmr_max_iterations is None else int(lsmr_max_iterations))
    if linear_solver=="lsmr":
        displacement,istop,iterations,residual_norm=matrix_free_lsmr_jax(
            matvec,rmatvec,target,initial,atol=lsmr_atol,btol=lsmr_btol,
            max_iterations=maximum)
    elif linear_solver=="spectral_pcg":
        equation_valid=equation_mask.astype(points.dtype)
        scale_count=jnp.maximum(jnp.sum(equation_mask),1)
        horizontal_scale=.25*jnp.sum(
            equation_valid*jnp.sum(k_matrix[...,0]**2,axis=-1))/scale_count
        vertical_scale=.25*jnp.sum(
            equation_valid*jnp.sum(k_matrix[...,1]**2,axis=-1))/scale_count
        diagonal_shift=jnp.sum(
            equation_valid*jnp.sum(gamma*gamma,axis=-1)
            +zero_displacement_scale*zero_displacement_scale)/scale_count
        displacement,istop,iterations,residual_norm=(
            matrix_free_spectral_pcg_jax(
                matvec,rmatvec,target,initial,active_mask,
                horizontal_scale,vertical_scale,diagonal_shift,
                atol=lsmr_atol,btol=lsmr_btol,max_iterations=maximum))
    else:
        raise ValueError(f"未知局部线性求解器: {linear_solver}")
    displacement=jnp.where(active_mask,displacement,0)
    displacement_vectors=displacement[...,None]*normal
    observed=(normal-tangent)/jnp.sqrt(
        1+jnp.sum(tangent*tangent,axis=-1,keepdims=True))
    output=points+displacement_vectors
    return (
        output,displacement,displacement_vectors,normal,slopes,observed,
        curvature,confidence,valid,valid&~active_mask,istop,iterations,
        residual_norm,jnp.sum(equation_mask),trusted_no_contact,
    )


def prepare_local_geometry_jax(
    points: Array, valid: Array, *, geometry_dtype: str | None = None,
) -> dict[str, Array]:
    """Prepare current-surface geometry for slope prediction and local solving.

    ``points`` is an H×W×3 array in mm and ``valid`` is its geometry mask.
    Differences use the input floating dtype; subsequent geometry calculations
    use ``geometry_dtype`` when specified, otherwise the input dtype.
    ``curvature_tensor`` contains the signed second fundamental form in the
    local orthonormal tangent basis, in mm⁻¹; ``valid`` describes its support.
    """
    points = jnp.asarray(points)
    valid = jnp.asarray(valid, jnp.bool_)
    if points.ndim != 3 or points.shape[-1] != 3 or min(points.shape[:2]) < 3:
        raise ValueError('points 必须是至少 3×3 的规则三维曲面点阵')
    if valid.shape != points.shape[:2]:
        raise ValueError('valid 的尺寸必须与 points 的前两维一致')
    if not jnp.issubdtype(points.dtype, jnp.floating):
        raise TypeError('points 必须使用浮点类型')
    (grid_valid, geometry_valid, interior, normal, frame, jacobian,
     metric_inverse, second, k_matrix, area) = _surface_geometry_jax(
         points, valid, geometry_dtype=geometry_dtype)
    curvature = k_matrix @ second @ jnp.swapaxes(k_matrix, -1, -2)
    geometry_valid = geometry_valid & jnp.all(jnp.isfinite(curvature), axis=(-1, -2))
    curvature = jnp.where(geometry_valid[..., None, None], curvature, 0)
    return {
        'grid_valid': grid_valid,
        'valid': geometry_valid,
        'interior': interior,
        'normal': normal,
        'frame': frame,
        'jacobian': jacobian,
        'metric_inverse': metric_inverse,
        'second': second,
        'k': k_matrix,
        'area': area,
        'curvature_tensor': curvature,
    }


def _erode_3x3_jax(mask: Array) -> Array:
    padded = jnp.pad(jnp.asarray(mask, jnp.uint8), ((1, 1), (1, 1)))
    return jax.lax.reduce_window(
        padded, jnp.uint8(1), jax.lax.min, (3, 3), (1, 1), 'VALID') > 0


def _shift_grid_jax(values: Array, row_offset: int, column_offset: int) -> Array:
    """Return values at each grid point's offset neighbour, padded with zero."""
    rows, columns = values.shape[:2]
    padding = ((1, 1), (1, 1)) + ((0, 0),) * (values.ndim - 2)
    padded = jnp.pad(values, padding)
    return padded[1 + row_offset:1 + row_offset + rows,
                  1 + column_offset:1 + column_offset + columns]


def _parity_closure_jax(unknown: Array, dtype) -> tuple[Array, Array, Array]:
    """Find the CPU Dirichlet closure on the actual four parity subgrids."""
    rows, columns = unknown.shape
    grid_rows = jnp.arange(rows)
    grid_columns = jnp.arange(columns)
    selected_rows, selected_columns, coefficients = [], [], []
    for row_parity in (0, 1):
        for column_parity in (0, 1):
            subgrid = (unknown & (grid_rows[:, None] % 2 == row_parity)
                       & (grid_columns[None, :] % 2 == column_parity))
            row_present = jnp.any(subgrid, axis=1)
            column_present = jnp.any(subgrid, axis=0)
            row0 = jnp.min(jnp.where(row_present, grid_rows, rows))
            row1 = jnp.min(jnp.where(row_present & (grid_rows > row0), grid_rows, rows))
            col0 = jnp.min(jnp.where(column_present, grid_columns, columns))
            col1 = jnp.min(jnp.where(column_present & (grid_columns > col0), grid_columns, columns))
            r0, r1 = jnp.minimum(row0, rows - 1), jnp.minimum(row1, rows - 1)
            c0, c1 = jnp.minimum(col0, columns - 1), jnp.minimum(col1, columns - 1)
            corner_rows = jnp.stack((r0, r0, r1, r1))
            corner_columns = jnp.stack((c0, c1, c0, c1))
            has_corners = (row1 < rows) & (col1 < columns) & jnp.all(
                unknown[corner_rows, corner_columns])
            row_denominator = jnp.maximum(row1 - row0, 1).astype(dtype)
            column_denominator = jnp.maximum(col1 - col0, 1).astype(dtype)
            row_weights = jnp.asarray([row1, -row0], dtype=dtype) / row_denominator
            column_weights = jnp.asarray([col1, -col0], dtype=dtype) / column_denominator
            corner_coefficients = (row_weights[:, None] * column_weights[None, :]).reshape(-1)
            first = jnp.argmax(subgrid.reshape(-1))
            fallback_row, fallback_column = first // columns, first % columns
            selected_rows.append(jnp.where(has_corners, corner_rows, fallback_row))
            selected_columns.append(jnp.where(has_corners, corner_columns, fallback_column))
            fallback_coefficients = jnp.array([1, 0, 0, 0], dtype=dtype) * jnp.any(subgrid)
            coefficients.append(jnp.where(has_corners, corner_coefficients, fallback_coefficients))
    return jnp.stack(selected_rows), jnp.stack(selected_columns), jnp.stack(coefficients)


def _fill_boundary_normals_jax(
    points: Array, valid: Array, boundary: Array, normals: Array,
) -> Array:
    """Fill missing boundary normals using valid one-sided tangents."""
    tangents, tangent_valid = [], []
    for dr, dc in ((0, 1), (1, 0)):
        before_valid = _shift_grid_jax(valid, -dr, -dc)
        after_valid = _shift_grid_jax(valid, dr, dc)
        before = _shift_grid_jax(points, -dr, -dc)
        after = _shift_grid_jax(points, dr, dc)
        tangent = jnp.where(
            (before_valid & after_valid)[..., None], after - before,
            jnp.where(after_valid[..., None], after - points, points - before))
        tangents.append(tangent)
        tangent_valid.append(before_valid | after_valid)
    cross = jnp.cross(tangents[0], tangents[1])
    length = jnp.linalg.norm(cross, axis=-1)
    scale = jnp.linalg.norm(tangents[0], axis=-1) * jnp.linalg.norm(tangents[1], axis=-1)
    usable = (tangent_valid[0] & tangent_valid[1] & jnp.isfinite(length)
              & jnp.isfinite(scale) & (length > 1e-12 * scale))
    filled = jnp.where(usable[..., None], cross / jnp.where(usable, length, 1)[..., None], 0)
    old_length = jnp.linalg.norm(normals, axis=-1)
    missing = boundary & (~jnp.isfinite(old_length) | (old_length <= 1e-12))
    return jnp.where(missing[..., None], filled, normals)


def solve_local_surface_jax(
    points: Array,
    valid: Array,
    geometry: dict[str, Array],
    slopes: Array,
    equation_valid: Array,
    trusted_no_contact: Array,
    *,
    displacement_zero_lambda_per_mm2: float,
    screened_poisson_lambda_per_mm2: float,
    lsmr_atol: float,
    lsmr_btol: float,
    lsmr_max_iterations: int | None,
    linear_solver: str = 'lsmr',
    solver_dtype: str | None = None,
    geometry_dtype: str | None = None,
    lsmr_backend: str = 'jax',
    cuda_device: jax.Device | None = None,
) -> dict[str, Array]:
    """Solve the offline local-displacement equations on device.

    Geometry and equation validity are independent H×W masks. Slopes are H×W×2
    dimensionless local tangent slopes, already combined with any zero-slope
    priors. Displacement and points use mm. Input float64 preserves the CPU
    reference precision when JAX x64 is enabled. ``solver_dtype='float32'``
    keeps geometry and physical neighbour distances at input precision while
    evaluating the linear operator and iterations in float32. Output fields
    match the corresponding LocalReconstructionResult arrays and diagnostics.
    ``geometry_dtype`` matches the option used to prepare ``geometry``; when
    omitted, inferred normals use the prepared geometry's dtype. The optional
    float32 CUDA LSMR solver requires the explicitly supplied CUDA device.
    """
    points = jnp.asarray(points)
    iteration_dtype = points.dtype if solver_dtype is None else jnp.dtype(solver_dtype)
    if iteration_dtype not in (jnp.dtype('float32'), jnp.dtype('float64')):
        raise ValueError('solver_dtype 必须是 float32 或 float64')
    if iteration_dtype == jnp.dtype('float64') and not jax.config.x64_enabled:
        raise ValueError('float64 求解需要启用 JAX x64')
    inferred_geometry_dtype = geometry['normal'].dtype
    if geometry_dtype is not None and jnp.dtype(geometry_dtype) != inferred_geometry_dtype:
        raise ValueError('geometry_dtype 必须与传入几何的精度一致')
    if lsmr_backend not in ('jax', 'cuda'):
        raise ValueError('lsmr_backend 必须是 jax 或 cuda')
    if lsmr_backend == 'cuda' and (linear_solver != 'lsmr' or iteration_dtype != jnp.dtype('float32')):
        raise ValueError('CUDA LSMR 需要 linear_solver=lsmr 和 float32 求解精度')
    valid = jnp.asarray(valid, jnp.bool_) & jnp.all(jnp.isfinite(points), axis=-1)
    equation_valid = jnp.asarray(equation_valid, jnp.bool_)
    trusted_no_contact = jnp.asarray(trusted_no_contact, jnp.bool_)
    slopes = jnp.asarray(slopes, points.dtype)
    unknown = _erode_3x3_jax(geometry['interior'])
    boundary = valid & ~unknown
    slopes = jnp.where(boundary[..., None], 0, slopes)
    equation_mask = geometry['valid'] & equation_valid & unknown
    has_photometric_equations = jnp.any(equation_mask)

    frame = geometry['frame']
    jacobian = geometry['jacobian']
    metric_inverse = geometry['metric_inverse']
    tangent = jnp.einsum('...ca,...a->...c', frame, slopes)
    parameter = jnp.einsum('...ab,...cb,...c->...a', metric_inverse, jacobian, tangent)
    shape_parameter = jnp.einsum('...ab,...b->...a', geometry['second'], parameter)
    curvature = jnp.einsum('...ca,...ab,...b->...c', jacobian, metric_inverse, shape_parameter)
    gamma = jnp.einsum('...ca,...c->...a', frame, curvature)
    gamma = jnp.where(equation_mask[..., None], gamma, 0).astype(iteration_dtype)
    k_matrix = jnp.where(equation_mask[..., None, None], geometry['k'], 0).astype(iteration_dtype)

    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
    neighbour_valid = valid[None, ...] & jnp.stack([
        _shift_grid_jax(valid, dr, dc) for dr, dc in directions])
    distances2 = jnp.stack([
        jnp.sum((_shift_grid_jax(points, dr, dc) - points) ** 2, axis=-1)
        for dr, dc in directions
    ])
    counts = jnp.sum(neighbour_valid, axis=0)
    mean_distances2 = jnp.sum(jnp.where(neighbour_valid, distances2, 0), axis=0) / jnp.maximum(counts, 1)
    h = jnp.sqrt(mean_distances2)
    inverse_distances2 = jnp.where(neighbour_valid, 1 / jnp.maximum(distances2, 1e-12), 0)
    total_inverse_distances2 = jnp.sum(inverse_distances2, axis=0)
    weights = inverse_distances2 / jnp.where(total_inverse_distances2 > 0, total_inverse_distances2, 1)
    hole = unknown & ~equation_valid & (counts > 0) & (h > 1e-12)
    inverse_h = jnp.where(hole, 1 / jnp.maximum(h, 1e-12), 0)
    hole_neighbour = (-weights * inverse_h[None, ...]).astype(iteration_dtype)
    inverse_h = inverse_h.astype(iteration_dtype)
    prior_scale = jnp.where(
        unknown,
        jnp.sqrt(jnp.asarray(screened_poisson_lambda_per_mm2, points.dtype)
                 + jnp.where(trusted_no_contact,
                             jnp.asarray(displacement_zero_lambda_per_mm2, points.dtype), 0)),
        0).astype(iteration_dtype)
    closure_rows, closure_columns, closure_coefficients = _parity_closure_jax(unknown, iteration_dtype)
    rows, columns = valid.shape
    size = rows * columns

    def matvec(displacement: Array) -> Array:
        active = jnp.where(unknown, displacement, 0)
        up, down, left, right = (_shift_grid_jax(active, dr, dc) for dr, dc in directions)
        gradient = (gamma * active[..., None]
                    + 0.5 * k_matrix[..., 0] * (right - left)[..., None]
                    + 0.5 * k_matrix[..., 1] * (down - up)[..., None])
        hole_values = inverse_h * active
        for index, neighbour in enumerate((up, down, left, right)):
            hole_values = hole_values + hole_neighbour[index] * neighbour
        closure = jnp.sum(closure_coefficients * active[closure_rows, closure_columns], axis=-1)
        return jnp.concatenate((gradient.reshape(-1), hole_values.reshape(-1),
                                (prior_scale * active).reshape(-1), closure))

    def rmatvec(values: Array) -> Array:
        gradient = values[:2 * size].reshape(rows, columns, 2)
        hole_values = values[2 * size:3 * size].reshape(rows, columns)
        prior_values = values[3 * size:4 * size].reshape(rows, columns)
        closure_values = values[4 * size:]
        result = jnp.sum(gradient * gamma, axis=-1)
        horizontal = 0.5 * jnp.sum(gradient * k_matrix[..., 0], axis=-1)
        vertical = 0.5 * jnp.sum(gradient * k_matrix[..., 1], axis=-1)
        result = (result + _shift_grid_jax(horizontal, 0, -1) - _shift_grid_jax(horizontal, 0, 1)
                  + _shift_grid_jax(vertical, -1, 0) - _shift_grid_jax(vertical, 1, 0)
                  + inverse_h * hole_values + prior_scale * prior_values)
        for index, (dr, dc) in enumerate(directions):
            result = result + _shift_grid_jax(hole_neighbour[index] * hole_values, -dr, -dc)
        result = result.at[closure_rows, closure_columns].add(
            closure_coefficients * closure_values[:, None])
        return jnp.where(unknown, result, 0)

    target = jnp.concatenate((jnp.where(equation_mask[..., None], slopes, 0)
                              .astype(iteration_dtype).reshape(-1),
                              jnp.zeros(2 * size + 4, iteration_dtype)))
    maximum = (jnp.maximum(200, 4 * jnp.sum(unknown))
               if lsmr_max_iterations is None else lsmr_max_iterations)
    initial = jnp.zeros((rows, columns), iteration_dtype)
    if linear_solver == 'lsmr':
        if lsmr_backend == 'cuda':
            from utils.cuda_lsmr import solve_cuda_lsmr
            displacement, istop, iterations, residual_norm = solve_cuda_lsmr(
                gamma, k_matrix, inverse_h, hole_neighbour, prior_scale, unknown,
                closure_rows, closure_columns, closure_coefficients, target,
                device=cuda_device, atol=lsmr_atol, btol=lsmr_btol,
                max_iterations=maximum)
        else:
            displacement, istop, iterations, residual_norm = matrix_free_lsmr_jax(
                matvec, rmatvec, target, initial, atol=lsmr_atol, btol=lsmr_btol,
                max_iterations=maximum)
    elif linear_solver == 'spectral_pcg':
        count = jnp.maximum(jnp.sum(equation_mask), 1)
        horizontal_scale = 0.25 * jnp.sum(k_matrix[..., 0] ** 2) / count
        vertical_scale = 0.25 * jnp.sum(k_matrix[..., 1] ** 2) / count
        diagonal_shift = (jnp.sum(gamma ** 2) + jnp.sum(prior_scale ** 2)) / count
        displacement, istop, iterations, residual_norm = matrix_free_spectral_pcg_jax(
            matvec, rmatvec, target, initial, unknown, horizontal_scale,
            vertical_scale, diagonal_shift, atol=lsmr_atol, btol=lsmr_btol,
            max_iterations=maximum)
    else:
        raise ValueError(f'未知局部线性求解器: {linear_solver}')
    displacement = jnp.where(unknown, displacement, 0)
    normal = _fill_boundary_normals_jax(points, valid, boundary, geometry['normal'])
    displacement_vectors = displacement[..., None] * normal
    output = points + displacement_vectors
    observed = normal - tangent
    observed_length = jnp.linalg.norm(observed, axis=-1)
    observed_valid = jnp.all(jnp.isfinite(observed), axis=-1) & (observed_length > 1e-12)
    observed = jnp.where(observed_valid[..., None],
                         observed / jnp.maximum(observed_length[..., None], 1e-15), 0)
    inferred = geometry['valid'] & unknown & ~equation_valid
    inferred_normal = _surface_geometry_jax(
        output, valid, geometry_dtype=inferred_geometry_dtype)[3]
    observed = jnp.where(inferred[..., None], inferred_normal, observed)
    observed = jnp.where(boundary[..., None], normal, observed)
    return {
        'xyz_out': output.astype(jnp.float32),
        'displacement': displacement.astype(jnp.float32),
        'displacement_vectors': displacement_vectors.astype(jnp.float32),
        'reference_normals': normal.astype(jnp.float32),
        'slopes': slopes.astype(jnp.float32),
        'observed_normals': observed.astype(jnp.float32),
        'curvature_correction': curvature.astype(jnp.float32),
        'valid_mask': valid,
        'boundary_mask': boundary,
        'inferred_mask': inferred,
        'solver_istop': istop,
        'solver_iterations': iterations,
        'solver_residual_norm': residual_norm,
        'has_photometric_equations': has_photometric_equations,
    }
