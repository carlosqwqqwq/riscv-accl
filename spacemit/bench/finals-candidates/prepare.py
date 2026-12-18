#!/usr/bin/env python3
"""从 k1-final-20261128-r1 源码树生成决赛候选补丁与校验清单。"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_SOURCE = REPO / 'final-release/runtime/source'
DEFAULT_OUT = REPO / 'spacemit/experiments/finals-candidate-patches'

BASE_FILES = {
    'ggml/include/spine-k1-defaults.h': '12613aa25ef5fbfefac21f050f22f9a83b19b435d2e56b030a6f8abf760440ec',
    'ggml/src/ggml-cpu/ggml-cpu.c': '2315688b8acd076764dede76fce3a80299d654fab4911bb2ef64885a6186c572',
    'ggml/src/ggml-cpu/ops.h': 'df47df0d864dec502a2bb8886c6644a65ad901703583773510b1a17af6eededd',
    'ggml/src/ggml-cpu/ops.cpp': 'c92c3eacf9a455265fae04de5dc44834ee578acbfdc07d3157189f43d665799d',
    'ggml/src/ggml-cpu/spine-k1-local-attention.h': '5aea657e6bdb81b752a032d3939d45066f30084a841271d579827bb8f4231663',
    'ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.h': '36de3f1dca984fdda413d1d05e5a0bae4c0138fd0dd5e010190d23045a8d2517',
    'ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp': '0a101c364aab377cd9f6510421f5540c784de0ed8d8de87ed2f2506dd7bb7294',
    'ggml/src/ggml-cpu/spacemit/ime.cpp': 'cc754497f456a8388590b83ac982e0f826749c28a730982132a79eb901277405',
    'ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp': 'dd9ec2d5596abde791281d7fa9eef75c997011d36624ae76d8fe5648c1cbbeba',
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f'{label}: expected 1 match, found {count}')
    return text.replace(old, new, 1)


def apply_p1(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)

    # 1. ops.h: declare fused ADD + RMS_NORM + MUL entry point
    ops_h = out['ggml/src/ggml-cpu/ops.h']
    ops_h = replace_once(
        ops_h,
        'void ggml_compute_forward_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul);',
        'void ggml_compute_forward_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul);\n'
        'void ggml_compute_forward_add_rms_norm_mul_fused(const struct ggml_compute_params * params, struct ggml_tensor * dst_add, struct ggml_tensor * dst_rms_norm, struct ggml_tensor * dst_mul);',
        'P1 ops.h',
    )
    out['ggml/src/ggml-cpu/ops.h'] = ops_h

    # 2. ops.cpp: RVV rms_norm (+ MUL), RVV l2_norm, and fused ADD + RMS_NORM + MUL
    ops_cpp = out['ggml/src/ggml-cpu/ops.cpp']
    ops_cpp = replace_once(
        ops_cpp,
        '''    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                ggml_float sum = 0.0;
                // worth switching to explicit SIMD?
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum += (ggml_float)(x[i00] * x[i00]);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                    const int64_t i11 = i01 % ne11;
                    const int64_t i12 = i02 % ne12;
                    const int64_t i13 = i03 % ne13;
                    const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        y[i00] = x[i00] * scale * w[i00];
                    }
                } else {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }''',
        '''#if defined(__riscv_v_intrinsic)
    const bool use_rvv_norm = spine_k1_flag("SPINE_K1_FUSE_V2") && dst->nb[0] == sizeof(float) &&
        (FUSE_OP == GGML_RMS_NORM_FUSE_OP_NONE || src1->nb[0] == sizeof(float));
#else
    const bool use_rvv_norm = false;
#endif

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

#if defined(__riscv_v_intrinsic)
                if (use_rvv_norm) {
                    size_t vl = __riscv_vsetvlmax_e32m4();
                    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                    int64_t i00 = 0;
                    for (; i00 < ne00; i00 += (int64_t) vl) {
                        vl = __riscv_vsetvl_e32m4(ne00 - i00);
                        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i00, vl);
                        vsum = __riscv_vfmacc_vv_f32m4(vsum, vx, vx, vl);
                    }
                    const size_t vl1 = __riscv_vsetvlmax_e32m1();
                    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
                    vfloat32m1_t v01 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(vsum, 0), __riscv_vget_v_f32m4_f32m1(vsum, 1), vl1);
                    vfloat32m1_t v23 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(vsum, 2), __riscv_vget_v_f32m4_f32m1(vsum, 3), vl1);
                    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfadd_vv_f32m1(v01, v23, vl1), vzero, vl1);
                    const float mean  = __riscv_vfmv_f_s_f32m1_f32(vred) / (float) ne00;
                    const float scale = 1.0f / sqrtf(mean + eps);
                    assert(scale > 0.0f);

                    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                        const int64_t i11 = i01 % ne11;
                        const int64_t i12 = i02 % ne12;
                        const int64_t i13 = i03 % ne13;
                        const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);
                        for (int64_t j = 0; j < ne00; j += (int64_t) vl) {
                            vl = __riscv_vsetvl_e32m4(ne00 - j);
                            const vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + j, vl);
                            const vfloat32m4_t vw = __riscv_vle32_v_f32m4(w + j, vl);
                            const vfloat32m4_t vy = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(vx, scale, vl), vw, vl);
                            __riscv_vse32_v_f32m4(y + j, vy, vl);
                        }
                    } else {
                        for (int64_t j = 0; j < ne00; j += (int64_t) vl) {
                            vl = __riscv_vsetvl_e32m4(ne00 - j);
                            const vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + j, vl);
                            __riscv_vse32_v_f32m4(y + j, __riscv_vfmul_vf_f32m4(vx, scale, vl), vl);
                        }
                    }
                    continue;
                }
#endif

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum += (ggml_float)(x[i00] * x[i00]);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                    const int64_t i11 = i01 % ne11;
                    const int64_t i12 = i02 % ne12;
                    const int64_t i13 = i03 % ne13;
                    const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        y[i00] = x[i00] * scale * w[i00];
                    }
                } else {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }''',
        'P1 ops.cpp rms_norm',
    )

    ops_cpp = replace_once(
        ops_cpp,
        '''void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}''',
        '''void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_compute_forward_add_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_add,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_add != nullptr && dst_rms_norm != nullptr && dst_mul != nullptr);
    GGML_ASSERT(dst_rms_norm->src[0] == dst_add);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * a = dst_add->src[0];
    const ggml_tensor * b = dst_add->src[1];
    const ggml_tensor * w = (dst_mul->src[0] == dst_rms_norm) ? dst_mul->src[1] : dst_mul->src[0];

    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(dst_add->type == GGML_TYPE_F32 && dst_mul->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(a, b) && ggml_are_same_shape(a, dst_add) && ggml_are_same_shape(a, dst_mul));
    GGML_ASSERT(a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) && dst_add->nb[0] == sizeof(float) &&
                dst_mul->nb[0] == sizeof(float) && w->nb[0] == sizeof(float));

    float eps = 0.0f;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne0 = a->ne[0];
    const int64_t ne1 = a->ne[1];
    const int64_t ne2 = a->ne[2];
    const int64_t ne3 = a->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                const float * pa = (const float *) ((const char *) a->data + i1*a->nb[1] + i2*a->nb[2] + i3*a->nb[3]);
                const float * pb = (const float *) ((const char *) b->data + i1*b->nb[1] + i2*b->nb[2] + i3*b->nb[3]);
                float * padd = (float *) ((char *) dst_add->data + i1*dst_add->nb[1] + i2*dst_add->nb[2] + i3*dst_add->nb[3]);
                float * pmul = (float *) ((char *) dst_mul->data + i1*dst_mul->nb[1] + i2*dst_mul->nb[2] + i3*dst_mul->nb[3]);
                const float * pw = (const float *) ((const char *) w->data +
                    (i1 % w->ne[1])*w->nb[1] + (i2 % w->ne[2])*w->nb[2] + (i3 % w->ne[3])*w->nb[3]);

#if defined(__riscv_v_intrinsic)
                size_t vl = __riscv_vsetvlmax_e32m4();
                vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int64_t i0 = 0; i0 < ne0; i0 += (int64_t) vl) {
                    vl = __riscv_vsetvl_e32m4(ne0 - i0);
                    const vfloat32m4_t va = __riscv_vle32_v_f32m4(pa + i0, vl);
                    const vfloat32m4_t vb = __riscv_vle32_v_f32m4(pb + i0, vl);
                    const vfloat32m4_t vs = __riscv_vfadd_vv_f32m4(va, vb, vl);
                    __riscv_vse32_v_f32m4(padd + i0, vs, vl);
                    vsum = __riscv_vfmacc_vv_f32m4(vsum, vs, vs, vl);
                }
                const size_t vl1 = __riscv_vsetvlmax_e32m1();
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
                vfloat32m1_t v01 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(vsum, 0), __riscv_vget_v_f32m4_f32m1(vsum, 1), vl1);
                vfloat32m1_t v23 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(vsum, 2), __riscv_vget_v_f32m4_f32m1(vsum, 3), vl1);
                vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfadd_vv_f32m1(v01, v23, vl1), vzero, vl1);
                const float scale = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(vred) / (float) ne0 + eps);
                assert(scale > 0.0f);
                for (int64_t i0 = 0; i0 < ne0; i0 += (int64_t) vl) {
                    vl = __riscv_vsetvl_e32m4(ne0 - i0);
                    const vfloat32m4_t vs = __riscv_vle32_v_f32m4(padd + i0, vl);
                    const vfloat32m4_t vw = __riscv_vle32_v_f32m4(pw + i0, vl);
                    const vfloat32m4_t vy = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(vs, scale, vl), vw, vl);
                    __riscv_vse32_v_f32m4(pmul + i0, vy, vl);
                }
#else
                ggml_float sum = 0.0;
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    const float s = pa[i0] + pb[i0];
                    padd[i0] = s;
                    sum += (ggml_float)(s * s);
                }
                const float scale = 1.0f / sqrtf((float)(sum / ne0) + eps);
                assert(scale > 0.0f);
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    pmul[i0] = padd[i0] * scale * pw[i0];
                }
#endif
            }
        }
    }
}''',
        'P1 ops.cpp add_rms_norm_mul',
    )

    ops_cpp = replace_once(
        ops_cpp,
        '''    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float xi = *(const float *) (x + i00*nb00);
                    sum += (ggml_float)(xi * xi);
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, (float *) y, scale);
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }''',
        '''#if defined(__riscv_v_intrinsic)
    const bool use_rvv_l2 = spine_k1_flag("SPINE_K1_FUSE_V2") && nb00 == sizeof(float) && nb0 == sizeof(float);
#else
    const bool use_rvv_l2 = false;
#endif

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

#if defined(__riscv_v_intrinsic)
                if (use_rvv_l2) {
                    const float * px = (const float *) x;
                    float * py = (float *) y;
                    size_t vl = __riscv_vsetvlmax_e32m4();
                    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                    for (int64_t i00 = 0; i00 < ne00; i00 += (int64_t) vl) {
                        vl = __riscv_vsetvl_e32m4(ne00 - i00);
                        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(px + i00, vl);
                        vsum = __riscv_vfmacc_vv_f32m4(vsum, vx, vx, vl);
                    }
                    const size_t vl1 = __riscv_vsetvlmax_e32m1();
                    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
                    vfloat32m1_t v01 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(vsum, 0), __riscv_vget_v_f32m4_f32m1(vsum, 1), vl1);
                    vfloat32m1_t v23 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(vsum, 2), __riscv_vget_v_f32m4_f32m1(vsum, 3), vl1);
                    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfadd_vv_f32m1(v01, v23, vl1), vzero, vl1);
                    const float scale = 1.0f / fmaxf(sqrtf(__riscv_vfmv_f_s_f32m1_f32(vred)), eps);
                    for (int64_t i00 = 0; i00 < ne00; i00 += (int64_t) vl) {
                        vl = __riscv_vsetvl_e32m4(ne00 - i00);
                        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(px + i00, vl);
                        __riscv_vse32_v_f32m4(py + i00, __riscv_vfmul_vf_f32m4(vx, scale, vl), vl);
                    }
                    continue;
                }
#endif

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float xi = *(const float *) (x + i00*nb00);
                    sum += (ggml_float)(xi * xi);
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, (float *) y, scale);
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }''',
        'P1 ops.cpp l2_norm',
    )
    out['ggml/src/ggml-cpu/ops.cpp'] = ops_cpp

    # 3. ggml-cpu.c: ADD+RMS_NORM+MUL fusion + Bernstein-condition safe sync elision
    cpu_c = out['ggml/src/ggml-cpu/ggml-cpu.c']
    cpu_c = replace_once(
        cpu_c,
        '''static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}''',
        '''static inline int spine_k1_c_flag(const char * name) {
    const char * v = getenv(name);
    return v && v[0] == '1' && v[1] == '\\0';
}

static int ggml_cpu_fuse_kind(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_ADD && spine_k1_c_flag("SPINE_K1_FUSE_V2")) {
        const enum ggml_op fuse_ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int outputs[] = { node_n, node_n + 2 };
        if (ggml_can_fuse_subgraph(cgraph, node_n, 3, fuse_ops, outputs, 2)) {
            struct ggml_tensor * norm_node = cgraph->nodes[node_n + 1];
            struct ggml_tensor * mul_node  = cgraph->nodes[node_n + 2];
            const struct ggml_tensor * a = node->src[0];
            const struct ggml_tensor * b = node->src[1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == norm_node)
                ? mul_node->src[1] : mul_node->src[0];
            if (norm_node->src[0] == node &&
                (mul_node->src[0] == norm_node || mul_node->src[1] == norm_node) &&
                mul_node->data != node->data &&
                a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && norm_node->type == GGML_TYPE_F32 &&
                mul_node->type == GGML_TYPE_F32 && mul_w->type == GGML_TYPE_F32 &&
                a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) &&
                node->nb[0] == sizeof(float) && mul_node->nb[0] == sizeof(float) &&
                mul_w->nb[0] == sizeof(float) && mul_w->ne[0] == norm_node->ne[0] &&
                ggml_are_same_shape(a, b) &&
                ggml_are_same_shape(node, norm_node) &&
                ggml_are_same_shape(norm_node, mul_node)) {
                return 2;
            }
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {
                return 1;
            }
        }
    }

    return 0;
}

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    const int n_fused = ggml_cpu_fuse_kind(cgraph, node_n, cplan);
    if (n_fused == 2) {
        ggml_compute_forward_add_rms_norm_mul_fused(
            params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1], cgraph->nodes[node_n + 2]);
        return 2;
    }
    if (n_fused == 1) {
        ggml_compute_forward_rms_norm_mul_fused(
            params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1]);
        return 1;
    }
    return 0;
}''',
        'P1 ggml-cpu.c try_fuse_ops',
    )

    cpu_c = replace_once(
        cpu_c,
        '''// Graph traversal callback for spert whole-graph kernel.
// Runs inside each AI core tile, called from adapter after setting t_spert_ctx.
static void ggml_graph_compute_spert_kernel(int ith, int nth, void * user_data) {
    struct ggml_spert_context * sctx = (struct ggml_spert_context *) user_data;

    const struct ggml_cgraph * cgraph = sctx->cgraph;
    const struct ggml_cplan  * cplan  = sctx->cplan;

    struct ggml_compute_params params = {
        /*.ith        =*/ ith,
        /*.nth        =*/ nth,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ &sctx->tp,  // shared: gives ops access to current_chunk
        /*.use_ref    =*/ cplan->use_ref,
    };
    
    // Traverse the entire graph (same logic as ggml_graph_compute_thread)
    for (int node_n = 0; node_n < cgraph->n_nodes; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];
        
        if (ggml_op_is_empty(node->op)) {
            continue;
        }
        
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        
        // Execute the operator (all ops go through here, including IME-accelerated ones)
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }
        
        // Sync after each node (replaces ggml_barrier in original threadpool path)
        if (node_n + 1 < cgraph->n_nodes) {
            spacemit_spert_grid_sync();
        }
    }
}''',
        '''enum { SPERT_MAX_WRITTEN = 32, SPERT_MAX_READ = 64 };

struct spert_mem_range {
    uintptr_t begin;
    uintptr_t end;
};

static inline struct spert_mem_range spert_tensor_root_range(const struct ggml_tensor * t) {
    const struct ggml_tensor * root = t;
    while (root->view_src != NULL) {
        root = root->view_src;
    }
    const uintptr_t begin = (uintptr_t) root->data;
    const size_t    bytes = ggml_nbytes(root);
    return (struct spert_mem_range) { begin, begin + bytes };
}

static inline bool spert_ranges_overlap(const struct spert_mem_range * a, const struct spert_mem_range * b) {
    return a->begin < b->end && b->begin < a->end;
}

static inline bool spert_range_list_overlaps(const struct spert_mem_range * list, int count, const struct spert_mem_range * r) {
    for (int i = 0; i < count; ++i) {
        if (spert_ranges_overlap(&list[i], r)) {
            return true;
        }
    }
    return false;
}

static inline bool spert_op_is_zero_workspace_stateless(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
            return node->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
            return !ggml_is_quantized(node->src[0]->type) && !ggml_is_quantized(node->type);
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
            return node->src[0]->type == GGML_TYPE_F32 || node->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_CONT:
            return !ggml_is_quantized(node->type);
        default:
            return false;
    }
}

static void spert_collect_span_io(
        const struct ggml_cgraph * cgraph,
        int start_n,
        int end_n,
        int n_fused,
        struct spert_mem_range * out_writes,
        int * n_writes,
        struct spert_mem_range * out_reads,
        int * n_reads) {

    *n_writes = 0;
    *n_reads  = 0;

    if (n_fused == 2) {
        const struct ggml_tensor * add_node  = cgraph->nodes[start_n];
        const struct ggml_tensor * norm_node = cgraph->nodes[start_n + 1];
        const struct ggml_tensor * mul_node  = cgraph->nodes[start_n + 2];
        const struct ggml_tensor * mul_w     = (mul_node->src[0] == norm_node) ? mul_node->src[1] : mul_node->src[0];
        out_writes[(*n_writes)++] = spert_tensor_root_range(add_node);
        out_writes[(*n_writes)++] = spert_tensor_root_range(mul_node);
        out_reads[(*n_reads)++]   = spert_tensor_root_range(add_node->src[0]);
        out_reads[(*n_reads)++]   = spert_tensor_root_range(add_node->src[1]);
        out_reads[(*n_reads)++]   = spert_tensor_root_range(mul_w);
        return;
    }

    if (n_fused == 1) {
        const struct ggml_tensor * norm_node = cgraph->nodes[start_n];
        const struct ggml_tensor * mul_node  = cgraph->nodes[start_n + 1];
        const struct ggml_tensor * mul_w     = (mul_node->src[0] == norm_node) ? mul_node->src[1] : mul_node->src[0];
        out_writes[(*n_writes)++] = spert_tensor_root_range(mul_node);
        out_reads[(*n_reads)++]   = spert_tensor_root_range(norm_node->src[0]);
        out_reads[(*n_reads)++]   = spert_tensor_root_range(mul_w);
        return;
    }

    const struct ggml_tensor * node = cgraph->nodes[start_n];
    out_writes[(*n_writes)++] = spert_tensor_root_range(node);
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (node->src[s] != NULL) {
            out_reads[(*n_reads)++] = spert_tensor_root_range(node->src[s]);
        }
    }
}

static bool spert_span_is_stateless(const struct ggml_cgraph * cgraph, int start_n, int end_n) {
    for (int idx = start_n; idx <= end_n; ++idx) {
        if (!spert_op_is_zero_workspace_stateless(cgraph->nodes[idx])) {
            return false;
        }
    }
    return true;
}

static int spert_next_compute_node(const struct ggml_cgraph * cgraph, int from_n) {
    for (int idx = from_n; idx < cgraph->n_nodes; ++idx) {
        const struct ggml_tensor * node = cgraph->nodes[idx];
        if (!ggml_op_is_empty(node->op) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return idx;
        }
    }
    return -1;
}

// Graph traversal callback for spert whole-graph kernel.
// Runs inside each AI core tile, called from adapter after setting t_spert_ctx.
static void ggml_graph_compute_spert_kernel(int ith, int nth, void * user_data) {
    struct ggml_spert_context * sctx = (struct ggml_spert_context *) user_data;

    const struct ggml_cgraph * cgraph = sctx->cgraph;
    const struct ggml_cplan  * cplan  = sctx->cplan;

    struct ggml_compute_params params = {
        /*.ith        =*/ ith,
        /*.nth        =*/ nth,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ &sctx->tp,  // shared: gives ops access to current_chunk
        /*.use_ref    =*/ cplan->use_ref,
    };

    const bool sync_elide = spine_k1_c_flag("SPINE_K1_SYNC_ELIDE") && !cplan->use_ref;
    struct spert_mem_range written_ranges[SPERT_MAX_WRITTEN];
    struct spert_mem_range read_ranges[SPERT_MAX_READ];
    int n_written = 0;
    int n_read    = 0;

    // Traverse the entire graph (same logic as ggml_graph_compute_thread)
    for (int node_n = 0; node_n < cgraph->n_nodes; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const int start_n = node_n;
        // Execute the operator (all ops go through here, including IME-accelerated ones)
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        const int next_n = spert_next_compute_node(cgraph, node_n + 1);
        if (next_n < 0) {
            continue;
        }

        bool can_elide = false;
        if (sync_elide && spert_span_is_stateless(cgraph, start_n, node_n)) {
            struct spert_mem_range cur_w[4], cur_r[GGML_MAX_SRC];
            int n_cw = 0, n_cr = 0;
            spert_collect_span_io(cgraph, start_n, node_n, n_fused, cur_w, &n_cw, cur_r, &n_cr);
            if (n_written + n_cw <= SPERT_MAX_WRITTEN && n_read + n_cr <= SPERT_MAX_READ) {
                for (int i = 0; i < n_cw; ++i) {
                    written_ranges[n_written++] = cur_w[i];
                }
                for (int i = 0; i < n_cr; ++i) {
                    read_ranges[n_read++] = cur_r[i];
                }

                const int next_fused = ggml_cpu_fuse_kind(cgraph, next_n, cplan);
                if (spert_span_is_stateless(cgraph, next_n, next_n + next_fused)) {
                    struct spert_mem_range nxt_w[4], nxt_r[GGML_MAX_SRC];
                    int n_nw = 0, n_nr = 0;
                    spert_collect_span_io(cgraph, next_n, next_n + next_fused, next_fused,
                        nxt_w, &n_nw, nxt_r, &n_nr);
                    can_elide = true;
                    for (int i = 0; i < n_nr; ++i) {
                        if (spert_range_list_overlaps(written_ranges, n_written, &nxt_r[i])) {
                            can_elide = false;
                            break;
                        }
                    }
                    for (int i = 0; i < n_nw && can_elide; ++i) {
                        if (spert_range_list_overlaps(written_ranges, n_written, &nxt_w[i]) ||
                            spert_range_list_overlaps(read_ranges, n_read, &nxt_w[i])) {
                            can_elide = false;
                            break;
                        }
                    }
                }
            }
        }

        if (!can_elide) {
            spacemit_spert_grid_sync();
            n_written = 0;
            n_read    = 0;
        }
    }
}''',
        'P1 ggml-cpu.c spert_kernel',
    )
    out['ggml/src/ggml-cpu/ggml-cpu.c'] = cpu_c
    return out


def apply_p2(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)
    adapter = out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp']
    adapter = replace_once(
        adapter,
        '''#include <cstdio>
#include <vector>''',
        '''#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>''',
        'P2 adapter includes',
    )
    adapter = replace_once(
        adapter,
        '''int spacemit_spert_launch_graph_kernel(void (*graph_kernel_fn)(int ith, int nth, void * user_data),
                                       void * user_data,
                                       int    n_tiles) {
    // Acquire a fresh stream (checks out n_tiles AI cores from the SHM arbiter) per graph
    // compute and release it on return. Keeping a stream alive across calls would pin those
    // cores forever and starve other backends (e.g. the ONNX runtime used for multimodal
    // inference); scoping it to this call releases the cores between graph computes.
    const auto & preferred_core_ids =
        ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;
    if (n_tiles <= 0 || static_cast<size_t>(n_tiles) > preferred_core_ids.size()) {
        fprintf(stderr,
                "[spert_adapter] invalid tile count %d for %zu preferred cores\\n",
                n_tiles,
                preferred_core_ids.size());
        return -1;
    }

    std::vector<int64_t> core_ids;
    core_ids.reserve(static_cast<size_t>(n_tiles));
    for (int i = 0; i < n_tiles; ++i) {
        core_ids.push_back(preferred_core_ids[static_cast<size_t>(i)]);
    }

    int64_t stream = spine_require_stream_with_config(n_tiles, core_ids.data());
    if (!stream) {
        fprintf(stderr, "[spert_adapter] spine_require_stream_with_config failed\\n");
        return -1;
    }

    graph_kernel_ctx gk;
    gk.fn        = graph_kernel_fn;
    gk.user_data = user_data;
    gk.n_tiles   = n_tiles;

    // Synchronous dispatch: launches the 1D grid and waits for all tiles to terminate.
    spine_parallel_dispatch_1d(stream, (void *) graph_kernel_wrapper, &gk, n_tiles);

    spine_release_stream(stream);
    return 0;
}''',
        '''namespace {
struct PersistentSpertStream {
    std::mutex           mu;
    int64_t              stream = 0;
    std::vector<int64_t> core_ids;

    ~PersistentSpertStream() {
        if (stream) {
            spine_release_stream(stream);
            stream = 0;
        }
    }
};

PersistentSpertStream & persistent_spert_stream() {
    static PersistentSpertStream holder;
    return holder;
}
}  // namespace

int spacemit_spert_launch_graph_kernel(void (*graph_kernel_fn)(int ith, int nth, void * user_data),
                                       void * user_data,
                                       int    n_tiles) {
    const auto & preferred_core_ids =
        ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;
    if (n_tiles <= 0 || static_cast<size_t>(n_tiles) > preferred_core_ids.size()) {
        fprintf(stderr,
                "[spert_adapter] invalid tile count %d for %zu preferred cores\\n",
                n_tiles,
                preferred_core_ids.size());
        return -1;
    }

    std::vector<int64_t> core_ids;
    core_ids.reserve(static_cast<size_t>(n_tiles));
    for (int i = 0; i < n_tiles; ++i) {
        core_ids.push_back(preferred_core_ids[static_cast<size_t>(i)]);
    }

    const char * persist_env = std::getenv("SPINE_K1_PERSIST_STREAM");
    const bool   persist     = persist_env && persist_env[0] == '1' && persist_env[1] == '\\0';

    graph_kernel_ctx gk;
    gk.fn        = graph_kernel_fn;
    gk.user_data = user_data;
    gk.n_tiles   = n_tiles;

    if (persist) {
        auto & holder = persistent_spert_stream();
        std::lock_guard<std::mutex> lock(holder.mu);
        if (!holder.stream || holder.core_ids != core_ids) {
            if (holder.stream) {
                spine_release_stream(holder.stream);
                holder.stream = 0;
                holder.core_ids.clear();
            }
            int64_t new_stream = spine_require_stream_with_config(n_tiles, core_ids.data());
            if (!new_stream) {
                fprintf(stderr, "[spert_adapter] spine_require_stream_with_config failed\\n");
                return -1;
            }
            holder.stream   = new_stream;
            holder.core_ids = std::move(core_ids);
        }
        spine_parallel_dispatch_1d(holder.stream, (void *) graph_kernel_wrapper, &gk, n_tiles);
        return 0;
    }

    int64_t stream = spine_require_stream_with_config(n_tiles, core_ids.data());
    if (!stream) {
        fprintf(stderr, "[spert_adapter] spine_require_stream_with_config failed\\n");
        return -1;
    }

    // Synchronous dispatch: launches the 1D grid and waits for all tiles to terminate.
    spine_parallel_dispatch_1d(stream, (void *) graph_kernel_wrapper, &gk, n_tiles);

    spine_release_stream(stream);
    return 0;
}''',
        'P2 adapter launch',
    )
    out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp'] = adapter
    return out


def apply_p3(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)

    # 1. spine-k1-local-attention.h: LMUL=2 hoisted-VL dot4 + FP32 value accumulation
    attn_h = out['ggml/src/ggml-cpu/spine-k1-local-attention.h']
    attn_h = replace_once(
        attn_h,
        '''    for (int h = 0; h < 4; ++h) {
        const int64_t head = 4*group + h;
        for (int d = 0; d < 256; ++d) scratch.output[d] = GGML_CPU_FP16_TO_FP32(scratch.value[h][d]);
        if (partials) {
            float * out = partials + head*stride;
            out[0] = scratch.maximum[h];
            out[1] = scratch.total[h];
            memcpy(out + 2, scratch.output, sizeof(scratch.output));
        } else {
            const float inv = scratch.total[h] == 0.0f ? 0.0f : 1.0f/scratch.total[h];
            ggml_vec_scale_f32(256, scratch.output, inv);
            memcpy((char *) dst->data + head*dst->nb[1], scratch.output, sizeof(scratch.output));
        }
    }
}''',
        '''    for (int h = 0; h < 4; ++h) {
        const int64_t head = 4*group + h;
        for (int d = 0; d < 256; ++d) scratch.output[d] = GGML_CPU_FP16_TO_FP32(scratch.value[h][d]);
        if (partials) {
            float * out = partials + head*stride;
            out[0] = scratch.maximum[h];
            out[1] = scratch.total[h];
            memcpy(out + 2, scratch.output, sizeof(scratch.output));
        } else {
            const float inv = scratch.total[h] == 0.0f ? 0.0f : 1.0f/scratch.total[h];
            ggml_vec_scale_f32(256, scratch.output, inv);
            memcpy((char *) dst->data + head*dst->nb[1], scratch.output, sizeof(scratch.output));
        }
    }
}

struct alignas(64) spine_k1_group_scratch_v2 {
    ggml_fp16_t query[4][256];
    float       value_f32[4][256];
    float       maximum[4];
    float       total[4];
};

static inline void spine_k1_dot4_v2(const ggml_fp16_t * key,
        const ggml_fp16_t query[4][256], float result[4]) {
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    const size_t vl16 = __riscv_vsetvl_e16m2(32);
    const size_t vl32 = __riscv_vsetvlmax_e32m4();
    const vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl32);
    vfloat32m4_t s0 = zero, s1 = zero, s2 = zero, s3 = zero;
    for (int i = 0; i < 256; i += 32) {
        const vfloat16m2_t ax  = __riscv_vle16_v_f16m2((const _Float16 *) (key + i), vl16);
        const vfloat16m2_t ay0 = __riscv_vle16_v_f16m2((const _Float16 *) (query[0] + i), vl16);
        const vfloat16m2_t ay1 = __riscv_vle16_v_f16m2((const _Float16 *) (query[1] + i), vl16);
        const vfloat16m2_t ay2 = __riscv_vle16_v_f16m2((const _Float16 *) (query[2] + i), vl16);
        const vfloat16m2_t ay3 = __riscv_vle16_v_f16m2((const _Float16 *) (query[3] + i), vl16);
        s0 = __riscv_vfwmacc_vv_f32m4(s0, ax, ay0, vl16);
        s1 = __riscv_vfwmacc_vv_f32m4(s1, ax, ay1, vl16);
        s2 = __riscv_vfwmacc_vv_f32m4(s2, ax, ay2, vl16);
        s3 = __riscv_vfwmacc_vv_f32m4(s3, ax, ay3, vl16);
    }
    const size_t vl1 = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
#define SPINE_REDUCE_V2(H) { \
        const vfloat32m1_t p01 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(s##H, 0), __riscv_vget_v_f32m4_f32m1(s##H, 1), vl1); \
        const vfloat32m1_t p23 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(s##H, 2), __riscv_vget_v_f32m4_f32m1(s##H, 3), vl1); \
        const vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfadd_vv_f32m1(p01, p23, vl1), vzero, vl1); \
        result[H] = __riscv_vfmv_f_s_f32m1_f32(red); }
    SPINE_REDUCE_V2(0); SPINE_REDUCE_V2(1); SPINE_REDUCE_V2(2); SPINE_REDUCE_V2(3);
#undef SPINE_REDUCE_V2
#else
    spine_k1_dot4(key, query, result);
#endif
}

static inline void spine_k1_scale_f32_256(float * dst, float scale) {
#if defined(__riscv_v_intrinsic)
    const size_t vl = __riscv_vsetvl_e32m4(32);
    for (int i = 0; i < 256; i += 32) {
        const vfloat32m4_t v = __riscv_vle32_v_f32m4(dst + i, vl);
        __riscv_vse32_v_f32m4(dst + i, __riscv_vfmul_vf_f32m4(v, scale, vl), vl);
    }
#else
    ggml_vec_scale_f32(256, dst, scale);
#endif
}

static inline void spine_k1_mad4_f32(float acc[4][256], const ggml_fp16_t * value,
        const float weight[4], const bool active[4]) {
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    const size_t vl16 = __riscv_vsetvl_e16m2(32);
    const size_t vl32 = __riscv_vsetvlmax_e32m4();
    for (int i = 0; i < 256; i += 32) {
        const vfloat16m2_t vx  = __riscv_vle16_v_f16m2((const _Float16 *) (value + i), vl16);
        const vfloat32m4_t vxf = __riscv_vfwcvt_f_f_v_f32m4(vx, vl16);
        for (int h = 0; h < 4; ++h) {
            if (active[h]) {
                vfloat32m4_t vy = __riscv_vle32_v_f32m4(acc[h] + i, vl32);
                vy = __riscv_vfmacc_vf_f32m4(vy, weight[h], vxf, vl32);
                __riscv_vse32_v_f32m4(acc[h] + i, vy, vl32);
            }
        }
    }
#else
    for (int h = 0; h < 4; ++h) {
        if (active[h]) {
            for (int i = 0; i < 256; ++i) {
                acc[h][i] += weight[h] * GGML_CPU_FP16_TO_FP32(value[i]);
            }
        }
    }
#endif
}

static void spine_k1_gqa_chunk_v2(const ggml_compute_params * p, ggml_tensor * dst,
        int64_t group, int64_t first, int64_t last, float * partials, int64_t stride) {
    GGML_UNUSED(p);
    spine_k1_group_scratch_v2 scratch;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const ggml_fp16_t * masks[4];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    const auto convert = ggml_get_type_traits_cpu(GGML_TYPE_F16)->from_float;
    for (int h = 0; h < 4; ++h) {
        const int64_t head = 4*group + h;
        convert((const float *) ((const char *) q->data + head*q->nb[2]), scratch.query[h], 256);
        memset(scratch.value_f32[h], 0, sizeof(scratch.value_f32[h]));
        scratch.maximum[h] = -INFINITY;
        scratch.total[h] = 0.0f;
        masks[h] = mask ? (const ggml_fp16_t *) ((const char *) mask->data +
            (head % mask->ne[2])*mask->nb[2]) : nullptr;
    }
    for (int64_t ic = first; ic < last; ++ic) {
        float score[4], weight[4] = {1, 1, 1, 1};
        bool active[4];
        const auto * key = (const ggml_fp16_t *) ((const char *) k->data + ic*k->nb[1] + group*k->nb[2]);
        const auto * value = (const ggml_fp16_t *) ((const char *) v->data + ic*v->nb[1] + group*v->nb[2]);
        spine_k1_dot4_v2(key, scratch.query, score);
        for (int h = 0; h < 4; ++h) {
            const float mv = masks[h] ? GGML_CPU_FP16_TO_FP32(masks[h][ic]) : 0.0f;
            active[h] = mv != -INFINITY;
            if (!active[h]) continue;
            const float s = score[h]*scale + mv;
            float ms = 1.0f;
            if (s > scratch.maximum[h]) {
                ms = expf(scratch.maximum[h] - s);
                scratch.maximum[h] = s;
                spine_k1_scale_f32_256(scratch.value_f32[h], ms);
            } else {
                weight[h] = expf(s - scratch.maximum[h]);
            }
            scratch.total[h] = scratch.total[h]*ms + weight[h];
        }
        spine_k1_mad4_f32(scratch.value_f32, value, weight, active);
    }
    for (int h = 0; h < 4; ++h) {
        const int64_t head = 4*group + h;
        if (partials) {
            float * out = partials + head*stride;
            out[0] = scratch.maximum[h];
            out[1] = scratch.total[h];
            memcpy(out + 2, scratch.value_f32[h], sizeof(scratch.value_f32[h]));
        } else {
            const float inv = scratch.total[h] == 0.0f ? 0.0f : 1.0f/scratch.total[h];
            spine_k1_scale_f32_256(scratch.value_f32[h], inv);
            memcpy((char *) dst->data + head*dst->nb[1], scratch.value_f32[h], sizeof(scratch.value_f32[h]));
        }
    }
}''',
        'P3 attention header',
    )
    out['ggml/src/ggml-cpu/spine-k1-local-attention.h'] = attn_h

    # 2. ops.cpp: dispatch to v2 & cover 2B nek1 >= 64 split-KV
    ops_cpp = out['ggml/src/ggml-cpu/ops.cpp']
    ops_cpp = replace_once(
        ops_cpp,
        '''    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;

    const bool requested_a = spine_k1_flag("SPINE_K1_FA_DECODE");
    const bool requested_b = spine_k1_flag("SPINE_K1_FA_GQA");
    if ((requested_a || requested_b) &&
            (requested_a == requested_b || !spine_k1_fa_shape(params, dst) ||
             (requested_b && neq2 != 4*nek2))) {
        spine_k1_fa_trace(params, dst, "reference", 0, nek1);
    }

    if (spine_k1_flag("SPINE_K1_TRACE") && spine_k1_flag("SPINE_K1_FA_GQA") &&
            !spine_k1_flag("SPINE_K1_FA_DECODE") && spine_k1_fa_shape(params, dst) &&
            neq2 == 4*nek2 && !use_split_kv_path && nek2 < nth) {
        spine_k1_fa_trace(params, dst, "reference-underfilled-groups", 0, nek1);
    }
    if (spine_k1_flag("SPINE_K1_FA_GQA") && !spine_k1_flag("SPINE_K1_FA_DECODE") &&
            spine_k1_fa_shape(params, dst) && neq2 == 4*nek2 &&
            (use_split_kv_path || nek2 >= nth)) {
        const int64_t chunk_size = (nek1 + nth - 1)/nth;
        const int64_t first = use_split_kv_path ? ith*chunk_size : 0;
        const int64_t last = use_split_kv_path ? std::min(first + chunk_size, nek1) : nek1;
        spine_k1_fa_trace(params, dst, "B1", first, last);
        if (ith == 0 && spine_k1_flag("SPINE_K1_TRACE")) {
            fprintf(stderr, "K1_FA group=4 stack_bytes=%zu shared=K,V\\n", sizeof(spine_k1_group_scratch));
        }
        if (use_split_kv_path) {
            const int64_t partial_size = 2 + DV;
            float * base = (float *) params->wdata + nth*(DK + 2*DV + CACHE_LINE_SIZE_F32);
            for (int64_t group = 0; group < nek2; ++group) {
                spine_k1_gqa_chunk(params, dst, group, first, last,
                    base + ith*partial_size, nth*partial_size);
            }
            ggml_barrier(params->threadpool);
            ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
        } else {
            for (int64_t group = ith; group < nek2; group += nth) {
                spine_k1_gqa_chunk(params, dst, group, 0, nek1, nullptr, 0);
            }
        }
        return;
    }''',
        '''    const bool requested_a = spine_k1_flag("SPINE_K1_FA_DECODE");
    const bool requested_b = spine_k1_flag("SPINE_K1_FA_GQA");
    const bool gqa_v2 = spine_k1_flag("SPINE_K1_FA_GQA_V2");
    const int64_t split_kv_min = (gqa_v2 && requested_b && !requested_a && nek2 < nth) ? 64 : 512;
    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= split_kv_min;

    if ((requested_a || requested_b) &&
            (requested_a == requested_b || !spine_k1_fa_shape(params, dst) ||
             (requested_b && neq2 != 4*nek2))) {
        spine_k1_fa_trace(params, dst, "reference", 0, nek1);
    }

    if (spine_k1_flag("SPINE_K1_TRACE") && spine_k1_flag("SPINE_K1_FA_GQA") &&
            !spine_k1_flag("SPINE_K1_FA_DECODE") && spine_k1_fa_shape(params, dst) &&
            neq2 == 4*nek2 && !use_split_kv_path && nek2 < nth) {
        spine_k1_fa_trace(params, dst, "reference-underfilled-groups", 0, nek1);
    }
    if (spine_k1_flag("SPINE_K1_FA_GQA") && !spine_k1_flag("SPINE_K1_FA_DECODE") &&
            spine_k1_fa_shape(params, dst) && neq2 == 4*nek2 &&
            (use_split_kv_path || nek2 >= nth)) {
        const int64_t chunk_size = (nek1 + nth - 1)/nth;
        const int64_t first = use_split_kv_path ? ith*chunk_size : 0;
        const int64_t last = use_split_kv_path ? std::min(first + chunk_size, nek1) : nek1;
        spine_k1_fa_trace(params, dst, "B1", first, last);
        if (ith == 0 && spine_k1_flag("SPINE_K1_TRACE")) {
            fprintf(stderr, "K1_FA group=4 stack_bytes=%zu shared=K,V\\n",
                gqa_v2 ? sizeof(spine_k1_group_scratch_v2) : sizeof(spine_k1_group_scratch));
        }
        auto chunk_fn = gqa_v2 ? spine_k1_gqa_chunk_v2 : spine_k1_gqa_chunk;
        if (use_split_kv_path) {
            const int64_t partial_size = 2 + DV;
            float * base = (float *) params->wdata + nth*(DK + 2*DV + CACHE_LINE_SIZE_F32);
            for (int64_t group = 0; group < nek2; ++group) {
                chunk_fn(params, dst, group, first, last,
                    base + ith*partial_size, nth*partial_size);
            }
            ggml_barrier(params->threadpool);
            ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
        } else {
            for (int64_t group = ith; group < nek2; group += nth) {
                chunk_fn(params, dst, group, 0, nek1, nullptr, 0);
            }
        }
        return;
    }''',
        'P3 ops.cpp dispatch',
    )
    out['ggml/src/ggml-cpu/ops.cpp'] = ops_cpp
    return out


def apply_p4(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)

    # 1. ime.cpp: allow Q8_0 K/V into wide_gqa prefill when SPINE_K1_FA_Q8_KV=1
    ime_cpp = out['ggml/src/ggml-cpu/spacemit/ime.cpp']
    ime_cpp = replace_once(
        ime_cpp,
        '''        const bool supported_prec  = (dst->op_params[3] == GGML_PREC_F32 || dst->op_params[3] == GGML_PREC_DEFAULT);
        const bool supported_types = (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
        // The 256-wide Qwen3.5 head uses the tiled kernel only. The one-chunk
        // path has vector loads that assume the head fits within 128 lanes.
        static const bool enable_wide_tile = [] {
            const char * env = std::getenv("SPINE_FA_WIDE_TILE");
            return !env || (env[0] == '1' && env[1] == '\\0');
        }();
        const bool wide_tile = enable_wide_tile && !params->use_ref &&
                               DK == 256 && DV == 256 && neq1 >= 2;
        const bool supported_shape = (DK > 0 && DK <= 128 && DV > 0 && DV <= 128) || wide_tile;
        // The wide tiled dot helper below loops over all 64 KV cells on VLEN=256.
        // Keep the original VLEN=1024 condition for the unmodified kernels.
        const bool supported_vlen  = wide_tile ? (__riscv_vlenb() == 32) : (__riscv_vlenb() == 128);

        if (!(supported_prec && supported_types && supported_shape && supported_vlen)) {
            ggml_compute_forward_flash_attn_ext(params, dst);
            return;
        }

        if (wide_tile) {
            static std::atomic<bool> logged { false };
            if (!logged.exchange(true)) {
                fprintf(stderr, "SPINE_FA_WIDE_TILE: RVV tiled attention enabled for 256-dim heads\\n");
            }
            if (spacemit_kernels::rvv::forward_flash_attn_ext_f16_tiled_wide_gqa(params, dst)) {
                return;
            }
        }''',
        '''        const bool supported_prec  = (dst->op_params[3] == GGML_PREC_F32 || dst->op_params[3] == GGML_PREC_DEFAULT);
        static const bool enable_wide_tile = [] {
            const char * env = std::getenv("SPINE_FA_WIDE_TILE");
            return !env || (env[0] == '1' && env[1] == '\\0');
        }();
        static const bool enable_q8_kv = [] {
            const char * env = std::getenv("SPINE_K1_FA_Q8_KV");
            return env && env[0] == '1' && env[1] == '\\0';
        }();
        const bool wide_f16 = enable_wide_tile && !params->use_ref &&
                              q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                              DK == 256 && DV == 256 && neq1 >= 2;
        const bool wide_q8  = enable_q8_kv && enable_wide_tile && !params->use_ref &&
                              q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
                              DK == 256 && DV == 256 && neq1 >= 2;
        const bool wide_tile       = wide_f16 || wide_q8;
        const bool supported_types = (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) || wide_q8;
        const bool supported_shape = (DK > 0 && DK <= 128 && DV > 0 && DV <= 128) || wide_tile;
        // The wide tiled dot helper below loops over all 64 KV cells on VLEN=256.
        // Keep the original VLEN=1024 condition for the unmodified kernels.
        const bool supported_vlen  = wide_tile ? (__riscv_vlenb() == 32) : (__riscv_vlenb() == 128);

        if (!(supported_prec && supported_types && supported_shape && supported_vlen)) {
            ggml_compute_forward_flash_attn_ext(params, dst);
            return;
        }

        if (wide_tile) {
            static std::atomic<bool> logged { false };
            if (!logged.exchange(true)) {
                fprintf(stderr, "SPINE_FA_WIDE_TILE: RVV tiled attention enabled for 256-dim heads\\n");
            }
            if (spacemit_kernels::rvv::forward_flash_attn_ext_f16_tiled_wide_gqa(params, dst)) {
                return;
            }
            if (wide_q8) {
                ggml_compute_forward_flash_attn_ext(params, dst);
                return;
            }
        }''',
        'P4 ime.cpp wide_q8',
    )
    out['ggml/src/ggml-cpu/spacemit/ime.cpp'] = ime_cpp

    # 2. rvv_kernels.cpp: add Q8_0 RVV unpack/transpose helpers & wide_gqa support
    rvv_cpp = out['ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp']
    rvv_cpp = replace_once(
        rvv_cpp,
        '''#include "common.h"
#include "ggml.h"
#include "ops.h"''',
        '''#include "common.h"
#if !defined(GGML_COMMON_DECL) && !defined(GGML_COMMON_DECL_CPP)
#define GGML_COMMON_DECL_CPP
#endif
#include "ggml-common.h"
#include "ggml.h"
#include "ops.h"''',
        'P4 rvv_kernels.cpp includes',
    )
    rvv_cpp = replace_once(
        rvv_cpp,
        '''bool forward_flash_attn_ext_f16_tiled_wide_gqa(const ggml_compute_params * params, ggml_tensor * dst) {
    static const bool enable_wide_gqa = [] {
        const char * env = std::getenv("SPINE_FA_WIDE_GQA");
        return !env || (env[0] == '1' && env[1] == '\\0');
    }();
    if (!enable_wide_gqa || params->use_ref || __riscv_vlenb() != 32) {
        return false;
    }

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
        return false;
    }

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne)
    GGML_TENSOR_LOCALS(size_t, nbq, q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne)
    GGML_TENSOR_LOCALS(size_t, nbk, k, nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v, ne)
    GGML_TENSOR_LOCALS(size_t, nbv, v, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t, nb, dst, nb)

    constexpr int64_t DK           = 256;
    constexpr int64_t DV           = 256;
    constexpr int64_t Q_GROUP_TILE = 32;
    constexpr int64_t KV_TILE_SZ   = ggml_fa_tile_config::KV;
    constexpr int64_t MAX_G        = 4;
    static_assert(KV_TILE_SZ == 64, "wide GQA expects KV tile size 64");

    if (neq0 != DK || nek0 != DK || nev0 != DV || ne0 != DV || neq1 < 2) {
        return false;
    }
    if (nbq0 != sizeof(float) || nbk0 != sizeof(_Float16) || nbv0 != sizeof(_Float16) || nb0 != sizeof(float)) {
        return false;
    }''',
        '''static inline void rvv_unpack_q8_0_rows_to_f16(_Float16 * dst, const char * src, size_t src_stride, int kv_tile) {
    const size_t vl = __riscv_vsetvl_e8m1(32);
    for (int r = 0; r < kv_tile; ++r) {
        const block_q8_0 * row = (const block_q8_0 *) (src + (size_t) r * src_stride);
        _Float16 * dst_row = dst + r * 256;
        for (int b = 0; b < 8; ++b) {
            _Float16 d_f16;
            memcpy(&d_f16, &row[b].d, sizeof(d_f16));
            const vint8m1_t   vq8  = __riscv_vle8_v_i8m1(row[b].qs, vl);
            const vint16m2_t  vq16 = __riscv_vsext_vf2_i16m2(vq8, vl);
            const vfloat16m2_t vf  = __riscv_vfmul_vf_f16m2(__riscv_vfcvt_f_x_v_f16m2(vq16, vl), d_f16, vl);
            __riscv_vse16_v_f16m2(dst_row + b * 32, vf, vl);
        }
    }
}

static inline void rvv_unpack_q8_0_transposed_to_f16(_Float16 * dst_nm, int64_t dst_stride, const char * src, size_t src_stride, int kv_tile) {
    constexpr int STRIP = 16;
    alignas(64) _Float16 tmp[STRIP * 256];
    for (int base = 0; base < kv_tile; base += STRIP) {
        const int n = std::min(STRIP, kv_tile - base);
        rvv_unpack_q8_0_rows_to_f16(tmp, src + (size_t) base * src_stride, src_stride, n);
        rvv_transposed_s16_mn_to_nm(
            (int8_t *) (dst_nm + base), dst_stride,
            (int8_t *) tmp, 256 * (int64_t) sizeof(_Float16),
            n, 256);
    }
}

bool forward_flash_attn_ext_f16_tiled_wide_gqa(const ggml_compute_params * params, ggml_tensor * dst) {
    static const bool enable_wide_gqa = [] {
        const char * env = std::getenv("SPINE_FA_WIDE_GQA");
        return !env || (env[0] == '1' && env[1] == '\\0');
    }();
    static const bool enable_q8_kv = [] {
        const char * env = std::getenv("SPINE_K1_FA_Q8_KV");
        return env && env[0] == '1' && env[1] == '\\0';
    }();
    if (!enable_wide_gqa || params->use_ref || __riscv_vlenb() != 32) {
        return false;
    }

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const bool kv_is_f16  = (k->type == GGML_TYPE_F16  && v->type == GGML_TYPE_F16);
    const bool kv_is_q8_0 = enable_q8_kv && (k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0);
    if (q->type != GGML_TYPE_F32 || (!kv_is_f16 && !kv_is_q8_0)) {
        return false;
    }

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne)
    GGML_TENSOR_LOCALS(size_t, nbq, q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne)
    GGML_TENSOR_LOCALS(size_t, nbk, k, nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v, ne)
    GGML_TENSOR_LOCALS(size_t, nbv, v, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t, nb, dst, nb)

    constexpr int64_t DK           = 256;
    constexpr int64_t DV           = 256;
    constexpr int64_t Q_GROUP_TILE = 32;
    constexpr int64_t KV_TILE_SZ   = ggml_fa_tile_config::KV;
    constexpr int64_t MAX_G        = 4;
    static_assert(KV_TILE_SZ == 64, "wide GQA expects KV tile size 64");

    if (neq0 != DK || nek0 != DK || nev0 != DV || ne0 != DV || neq1 < 2) {
        return false;
    }
    const size_t expected_kv_nb0 = kv_is_q8_0 ? sizeof(block_q8_0) : sizeof(_Float16);
    if (nbq0 != sizeof(float) || nbk0 != expected_kv_nb0 || nbv0 != expected_kv_nb0 || nb0 != sizeof(float)) {
        return false;
    }''',
        'P4 rvv_kernels.cpp wide_gqa head',
    )
    rvv_cpp = replace_once(
        rvv_cpp,
        '''                rvv_transposed_s16_mn_to_nm((int8_t *) KV_f16, KV_TILE_SZ * sizeof(_Float16),
                                            (int8_t *) (k_base_ptr + ic * nbk1), nbk1, kv_tile, DK);''',
        '''                if (kv_is_q8_0) {
                    rvv_unpack_q8_0_transposed_to_f16(KV_f16, KV_TILE_SZ * sizeof(_Float16),
                                                      k_base_ptr + ic * nbk1, nbk1, kv_tile);
                } else {
                    rvv_transposed_s16_mn_to_nm((int8_t *) KV_f16, KV_TILE_SZ * sizeof(_Float16),
                                                (int8_t *) (k_base_ptr + ic * nbk1), nbk1, kv_tile, DK);
                }''',
        'P4 rvv_kernels.cpp K unpack',
    )
    rvv_cpp = replace_once(
        rvv_cpp,
        '''                rvv_copy_512b_rows_f16(KV_f16, v_base_ptr + ic * nbv1, (int64_t) nbv1, kv_tile);''',
        '''                if (kv_is_q8_0) {
                    rvv_unpack_q8_0_rows_to_f16(KV_f16, v_base_ptr + ic * nbv1, nbv1, kv_tile);
                } else {
                    rvv_copy_512b_rows_f16(KV_f16, v_base_ptr + ic * nbv1, (int64_t) nbv1, kv_tile);
                }''',
        'P4 rvv_kernels.cpp V unpack',
    )
    out['ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp'] = rvv_cpp

    # 3. spine-k1-local-attention.h: add Q8_0 GQA decode kernel
    attn_h = out['ggml/src/ggml-cpu/spine-k1-local-attention.h']
    attn_h = replace_once(
        attn_h,
        '#include "spine-k1-defaults.h"',
        '#if !defined(GGML_COMMON_DECL) && !defined(GGML_COMMON_DECL_CPP)\n'
        '#define GGML_COMMON_DECL_CPP\n'
        '#endif\n'
        '#include "ggml-common.h"\n'
        '#include "spine-k1-defaults.h"',
        'P4 attention header include',
    )
    q8_decode_code = '''
static bool spine_k1_fa_q8_shape(const ggml_compute_params * p, const ggml_tensor * dst) {
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    if (__riscv_vsetvlmax_e8m1() != 32) return false;
#else
    return false;
#endif
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    float bias, cap;
    memcpy(&bias, dst->op_params + 1, sizeof(bias));
    memcpy(&cap, dst->op_params + 2, sizeof(cap));
    return !p->use_ref && p->nth == 4 &&
        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
        q->ne[0] == 256 && k->ne[0] == 256 && v->ne[0] == 256 &&
        q->ne[1] == 1 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        k->ne[1] > 0 && k->ne[1] == v->ne[1] &&
        k->ne[2] > 0 && k->ne[2] == v->ne[2] && q->ne[2] == 4 * k->ne[2] &&
        q->nb[0] == sizeof(float) && k->nb[0] == sizeof(block_q8_0) && v->nb[0] == sizeof(block_q8_0) &&
        dst->nb[0] == sizeof(float) && dst->nb[1] == 256 * sizeof(float) &&
        bias == 0.0f && cap == 0.0f && dst->src[4] == nullptr;
}

struct alignas(64) spine_k1_group_scratch_q8 {
    float query[4][256];
    float value_f32[4][256];
    float maximum[4];
    float total[4];
};

static inline void spine_k1_dot4_q8_0(const block_q8_0 * kb,
        const float query[4][256], float result[4]) {
#if defined(__riscv_v_intrinsic)
    const size_t vl8  = __riscv_vsetvl_e8m1(32);
    const size_t vl32 = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t s0 = __riscv_vfmv_v_f_f32m4(0.0f, vl32);
    vfloat32m4_t s1 = s0, s2 = s0, s3 = s0;
    for (int b = 0; b < 8; ++b) {
        const float d = GGML_CPU_FP16_TO_FP32(kb[b].d);
        const vint8m1_t   vq8  = __riscv_vle8_v_i8m1(kb[b].qs, vl8);
        const vint32m4_t  vq32 = __riscv_vsext_vf4_i32m4(vq8, vl32);
        const vfloat32m4_t vk  = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(vq32, vl32), d, vl32);
        const int off = b * 32;
        s0 = __riscv_vfmacc_vv_f32m4(s0, vk, __riscv_vle32_v_f32m4(query[0] + off, vl32), vl32);
        s1 = __riscv_vfmacc_vv_f32m4(s1, vk, __riscv_vle32_v_f32m4(query[1] + off, vl32), vl32);
        s2 = __riscv_vfmacc_vv_f32m4(s2, vk, __riscv_vle32_v_f32m4(query[2] + off, vl32), vl32);
        s3 = __riscv_vfmacc_vv_f32m4(s3, vk, __riscv_vle32_v_f32m4(query[3] + off, vl32), vl32);
    }
    const size_t vl1 = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
#define SPINE_REDUCE_Q8(H) { \
        const vfloat32m1_t p01 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(s##H, 0), __riscv_vget_v_f32m4_f32m1(s##H, 1), vl1); \
        const vfloat32m1_t p23 = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(s##H, 2), __riscv_vget_v_f32m4_f32m1(s##H, 3), vl1); \
        const vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfadd_vv_f32m1(p01, p23, vl1), vzero, vl1); \
        result[H] = __riscv_vfmv_f_s_f32m1_f32(red); }
    SPINE_REDUCE_Q8(0); SPINE_REDUCE_Q8(1); SPINE_REDUCE_Q8(2); SPINE_REDUCE_Q8(3);
#undef SPINE_REDUCE_Q8
#else
    for (int h = 0; h < 4; ++h) {
        float acc = 0.0f;
        for (int b = 0; b < 8; ++b) {
            const float d = GGML_CPU_FP16_TO_FP32(kb[b].d);
            for (int i = 0; i < 32; ++i) {
                acc += d * (float) kb[b].qs[i] * query[h][b * 32 + i];
            }
        }
        result[h] = acc;
    }
#endif
}

static inline void spine_k1_mad4_q8_0(float acc[4][256], const block_q8_0 * vb,
        const float weight[4], const bool active[4]) {
#if defined(__riscv_v_intrinsic)
    const size_t vl8  = __riscv_vsetvl_e8m1(32);
    const size_t vl32 = __riscv_vsetvlmax_e32m4();
    for (int b = 0; b < 8; ++b) {
        const float d = GGML_CPU_FP16_TO_FP32(vb[b].d);
        const vint8m1_t   vq8  = __riscv_vle8_v_i8m1(vb[b].qs, vl8);
        const vint32m4_t  vq32 = __riscv_vsext_vf4_i32m4(vq8, vl32);
        const vfloat32m4_t vq  = __riscv_vfcvt_f_x_v_f32m4(vq32, vl32);
        const int off = b * 32;
        for (int h = 0; h < 4; ++h) {
            if (active[h]) {
                const float eff_w = weight[h] * d;
                vfloat32m4_t vy = __riscv_vle32_v_f32m4(acc[h] + off, vl32);
                vy = __riscv_vfmacc_vf_f32m4(vy, eff_w, vq, vl32);
                __riscv_vse32_v_f32m4(acc[h] + off, vy, vl32);
            }
        }
    }
#else
    for (int b = 0; b < 8; ++b) {
        const float d = GGML_CPU_FP16_TO_FP32(vb[b].d);
        for (int h = 0; h < 4; ++h) {
            if (active[h]) {
                const float eff_w = weight[h] * d;
                for (int i = 0; i < 32; ++i) {
                    acc[h][b * 32 + i] += eff_w * (float) vb[b].qs[i];
                }
            }
        }
    }
#endif
}

static void spine_k1_gqa_chunk_q8_0(const ggml_compute_params * p, ggml_tensor * dst,
        int64_t group, int64_t first, int64_t last, float * partials, int64_t stride) {
    GGML_UNUSED(p);
    spine_k1_group_scratch_q8 scratch;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const ggml_fp16_t * masks[4];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    for (int h = 0; h < 4; ++h) {
        const int64_t head = 4*group + h;
        memcpy(scratch.query[h], (const char *) q->data + head*q->nb[2], sizeof(scratch.query[h]));
        memset(scratch.value_f32[h], 0, sizeof(scratch.value_f32[h]));
        scratch.maximum[h] = -INFINITY;
        scratch.total[h] = 0.0f;
        masks[h] = mask ? (const ggml_fp16_t *) ((const char *) mask->data +
            (head % mask->ne[2])*mask->nb[2]) : nullptr;
    }
    for (int64_t ic = first; ic < last; ++ic) {
        float score[4], weight[4] = {1, 1, 1, 1};
        bool active[4];
        const auto * kb = (const block_q8_0 *) ((const char *) k->data + ic*k->nb[1] + group*k->nb[2]);
        const auto * vb = (const block_q8_0 *) ((const char *) v->data + ic*v->nb[1] + group*v->nb[2]);
        spine_k1_dot4_q8_0(kb, scratch.query, score);
        for (int h = 0; h < 4; ++h) {
            const float mv = masks[h] ? GGML_CPU_FP16_TO_FP32(masks[h][ic]) : 0.0f;
            active[h] = mv != -INFINITY;
            if (!active[h]) continue;
            const float s = score[h]*scale + mv;
            float ms = 1.0f;
            if (s > scratch.maximum[h]) {
                ms = expf(scratch.maximum[h] - s);
                scratch.maximum[h] = s;
                ggml_vec_scale_f32(256, scratch.value_f32[h], ms);
            } else {
                weight[h] = expf(s - scratch.maximum[h]);
            }
            scratch.total[h] = scratch.total[h]*ms + weight[h];
        }
        spine_k1_mad4_q8_0(scratch.value_f32, vb, weight, active);
    }
    for (int h = 0; h < 4; ++h) {
        const int64_t head = 4*group + h;
        if (partials) {
            float * out = partials + head*stride;
            out[0] = scratch.maximum[h];
            out[1] = scratch.total[h];
            memcpy(out + 2, scratch.value_f32[h], sizeof(scratch.value_f32[h]));
        } else {
            const float inv = scratch.total[h] == 0.0f ? 0.0f : 1.0f/scratch.total[h];
            ggml_vec_scale_f32(256, scratch.value_f32[h], inv);
            memcpy((char *) dst->data + head*dst->nb[1], scratch.value_f32[h], sizeof(scratch.value_f32[h]));
        }
    }
}
'''
    attn_h = attn_h.rstrip() + '\n' + q8_decode_code
    out['ggml/src/ggml-cpu/spine-k1-local-attention.h'] = attn_h

    # 4. ops.cpp: dispatch Q8_0 GQA decode (supports standalone or after P3)
    ops_cpp = out['ggml/src/ggml-cpu/ops.cpp']
    q8_dispatch = '''    if (spine_k1_flag("SPINE_K1_FA_Q8_KV") && spine_k1_flag("SPINE_K1_FA_GQA") &&
            !spine_k1_flag("SPINE_K1_FA_DECODE") && spine_k1_fa_q8_shape(params, dst)) {
        const bool q8_split_kv = nek1 >= (nek2 < nth ? 64 : 512);
        if (q8_split_kv || nek2 >= nth) {
            const int64_t chunk_size = (nek1 + nth - 1)/nth;
            const int64_t first = q8_split_kv ? ith*chunk_size : 0;
            const int64_t last  = q8_split_kv ? std::min(first + chunk_size, nek1) : nek1;
            spine_k1_fa_trace(params, dst, "B1-Q8", first, last);
            if (q8_split_kv) {
                const int64_t partial_size = 2 + DV;
                float * base = (float *) params->wdata + nth*(DK + 2*DV + CACHE_LINE_SIZE_F32);
                for (int64_t group = 0; group < nek2; ++group) {
                    spine_k1_gqa_chunk_q8_0(params, dst, group, first, last,
                        base + ith*partial_size, nth*partial_size);
                }
                ggml_barrier(params->threadpool);
                ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
            } else {
                for (int64_t group = ith; group < nek2; group += nth) {
                    spine_k1_gqa_chunk_q8_0(params, dst, group, 0, nek1, nullptr, 0);
                }
            }
            return;
        }
    }

'''
    if 'const bool requested_a = spine_k1_flag("SPINE_K1_FA_DECODE");' in ops_cpp:
        ops_cpp = replace_once(
            ops_cpp,
            '    const bool requested_a = spine_k1_flag("SPINE_K1_FA_DECODE");',
            q8_dispatch + '    const bool requested_a = spine_k1_flag("SPINE_K1_FA_DECODE");',
            'P4 ops.cpp after P3',
        )
    else:
        ops_cpp = replace_once(
            ops_cpp,
            '    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);',
            q8_dispatch + '    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);',
            'P4 ops.cpp standalone',
        )
    out['ggml/src/ggml-cpu/ops.cpp'] = ops_cpp
    return out


def apply_p5(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)

    # 1. spacemit_spert_adapter.h: declare native pool & active group helpers
    adapter_h = out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.h']
    adapter_h = replace_once(
        adapter_h,
        'void *spacemit_spert_shared_buffer(long *size); // per-tile TCM scratch',
        'void *spacemit_spert_shared_buffer(long *size); // per-tile TCM scratch\n'
        'int   spacemit_spert_native_pool_enabled(void);\n'
        'int   spacemit_spert_max_native_cores(void);\n'
        'void  spacemit_spert_set_active_group(int use_ime_subset);',
        'P5 adapter.h',
    )
    out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.h'] = adapter_h

    # 2. spacemit_spert_adapter.cpp: fast atomic barrier + 4+4 hetero native pthread pool
    adapter = out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp']
    if '#include <mutex>' in adapter:
        adapter = replace_once(
            adapter,
            '''#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>''',
            '''#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

#include "spine_tcm.h"''',
            'P5 adapter includes after P2',
        )
    else:
        adapter = replace_once(
            adapter,
            '''#include <cstdio>
#include <vector>''',
            '''#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

#include "spine_tcm.h"''',
            'P5 adapter includes standalone',
        )

    adapter = replace_once(
        adapter,
        '''static thread_local int64_t t_ctx = 0;

extern "C" {

void spacemit_spert_grid_sync(void) {
    if (t_ctx) {
        // Whole-grid barrier: synchronize all tiles of this launch via the
        // spine-runtime C ABI.
        spine_ctx_sync(t_ctx);
    }
}

void * spacemit_spert_shared_buffer(long * out_size) {
    if (t_ctx) {
        spert::SharedBufferView v = spert::detail::ctx_shared_buffer();
        if (out_size) {
            *out_size = (long) v.size;
        }
        return v.data;
    }
    if (out_size) {
        *out_size = 0;
    }
    return nullptr;
}

struct graph_kernel_ctx {
    void (*fn)(int ith, int nth, void * ud);
    void * user_data;
    int    n_tiles;
};

// C ABI kernel entry: void(int64_t ctx, void * function_args), invoked once per tile.
static void graph_kernel_wrapper(int64_t ctx, void * function_args) {
    graph_kernel_ctx * gk = (graph_kernel_ctx *) function_args;
    t_ctx = ctx;
    const int ith = (int) spine_grid(ctx, 0);
    gk->fn(ith, gk->n_tiles, gk->user_data);
    t_ctx = 0;
}''',
        '''namespace {

struct alignas(64) k1_fast_barrier_t {
    alignas(64) std::atomic<uint32_t> arrived { 0 };
    alignas(64) std::atomic<uint32_t> phase { 0 };
    alignas(64) uint32_t              total { 0 };
};

inline void k1_fast_barrier_init(k1_fast_barrier_t * b, uint32_t total) {
    b->arrived.store(0, std::memory_order_relaxed);
    b->phase.store(0, std::memory_order_relaxed);
    b->total = total;
}

inline void k1_fast_barrier_wait(k1_fast_barrier_t * b) {
    if (!b || b->total <= 1) {
        return;
    }
    const uint32_t p = b->phase.load(std::memory_order_relaxed);
    if (b->arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == b->total) {
        b->arrived.store(0, std::memory_order_relaxed);
        b->phase.store(p + 1, std::memory_order_release);
    } else {
        while (b->phase.load(std::memory_order_acquire) == p) {
            __asm__ volatile("pause" ::: "memory");
        }
    }
}

bool k1_env_flag_enabled(const char * name) {
    const char * v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\\0';
}

bool k1_maps_has_dev_tcm() {
    std::FILE * fp = std::fopen("/proc/self/maps", "r");
    if (!fp) {
        return false;
    }
    char line[512];
    bool found = false;
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (std::strstr(line, "/dev/tcm") != nullptr) {
            found = true;
            break;
        }
    }
    std::fclose(fp);
    return found;
}

void k1_pin_current_thread(int core_id) {
    if (k1_env_flag_enabled("SPINE_K1_NO_PIN") || core_id < 0) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

struct NativeHeteroPool {
    std::mutex              launch_mu;
    std::mutex              wake_mu;
    std::condition_variable cv;
    std::vector<int>        ordered_cores;
    std::vector<void *>     scratch_buffers;
    std::vector<void *>     tcm_buffers;
    std::vector<std::thread> workers;
    int                     n_ime_cores = 0;
    long                    tcm_buf_size = 0;
    uint64_t                job_gen     = 0;
    bool                    stop        = false;
    bool                    initialized = false;
    bool                    tcm_attempted = false;

    void (*active_fn)(int ith, int nth, void * ud) = nullptr;
    void *            active_ud    = nullptr;
    int               active_tiles = 0;
    k1_fast_barrier_t barrier_all;
    k1_fast_barrier_t barrier_ime;
    std::atomic<uint32_t> done_remaining { 0 };

    static constexpr long kScratchBytes = 131072;

    void ensure_topology() {
        if (!ordered_cores.empty()) {
            return;
        }
        const auto & env = ggml::cpu::riscv64_spacemit::global_spine_env_info;
        for (int cid : env.perfer_core_ids) {
            if (std::find(ordered_cores.begin(), ordered_cores.end(), cid) == ordered_cores.end()) {
                ordered_cores.push_back(cid);
            }
        }
        n_ime_cores = static_cast<int>(ordered_cores.size());
        const int hw_total = std::min(16, std::max<int>(env.num_cores, n_ime_cores));
        for (int cid = 0; cid < hw_total; ++cid) {
            if (std::find(ordered_cores.begin(), ordered_cores.end(), cid) == ordered_cores.end()) {
                ordered_cores.push_back(cid);
            }
        }
        if (ordered_cores.empty()) {
            ordered_cores.push_back(0);
        }
        if (n_ime_cores <= 0) {
            n_ime_cores = static_cast<int>(ordered_cores.size());
        }
    }

    void ensure_scratch_buffers(size_t n) {
        if (!scratch_buffers.empty()) {
            return;
        }
        scratch_buffers.assign(n, nullptr);
        for (size_t i = 0; i < n; ++i) {
            void * ptr = nullptr;
            if (posix_memalign(&ptr, 64, static_cast<size_t>(kScratchBytes)) == 0) {
                scratch_buffers[i] = ptr;
            }
        }
    }

    void ensure_tcm_initialized(size_t n) {
        if (tcm_attempted) {
            return;
        }
        tcm_attempted = true;
        tcm_buffers.assign(n, nullptr);
        if (spine_tcm_open_handle(nullptr) != 0 || spine_tcm_is_available() != 1) {
            return;
        }
        spine_tcm_mem_info_t info {};
        if (spine_tcm_mem_info(&info) != 0 || info.is_fake_tcm || info.blk_size == 0 || info.blk_num == 0) {
            return;
        }
        const size_t need_slots = std::min<size_t>(n, static_cast<size_t>(std::max(1, n_ime_cores)));
        if (need_slots > 4 || info.blk_num < need_slots) {
            return;
        }
        bool all_ok = true;
        for (size_t i = 0; i < need_slots; ++i) {
            tcm_buffers[i] = spine_tcm_mem_get(static_cast<int>(i));
            if (!tcm_buffers[i]) {
                all_ok = false;
            }
        }
        if (!all_ok || !k1_maps_has_dev_tcm()) {
            for (size_t i = 0; i < need_slots; ++i) {
                if (tcm_buffers[i]) {
                    (void) spine_tcm_mem_free(static_cast<int>(i));
                    tcm_buffers[i] = nullptr;
                }
            }
            return;
        }
        tcm_buf_size = static_cast<long>(info.blk_size);
    }

    void ensure_started() {
        ensure_topology();
        if (initialized) {
            return;
        }
        const size_t n = ordered_cores.size();
        for (size_t i = 1; i < n; ++i) {
            workers.emplace_back([this, slot = static_cast<int>(i)]() {
                k1_pin_current_thread(ordered_cores[static_cast<size_t>(slot)]);
                uint64_t seen_gen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(wake_mu);
                        cv.wait(lk, [this, &seen_gen]() { return stop || job_gen != seen_gen; });
                        if (stop) {
                            return;
                        }
                        seen_gen = job_gen;
                    }
                    if (slot < active_tiles) {
                        run_slot(slot);
                        done_remaining.fetch_sub(1, std::memory_order_acq_rel);
                    }
                }
            });
        }
        initialized = true;
    }

    ~NativeHeteroPool() {
        if (initialized) {
            {
                std::lock_guard<std::mutex> lk(wake_mu);
                stop = true;
            }
            cv.notify_all();
            for (auto & t : workers) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
        for (size_t i = 0; i < tcm_buffers.size() && i < 4; ++i) {
            if (tcm_buffers[i]) {
                (void) spine_tcm_mem_free(static_cast<int>(i));
            }
        }
        for (void * ptr : scratch_buffers) {
            std::free(ptr);
        }
    }

    void run_slot(int slot);

    int launch(void (*fn)(int ith, int nth, void * ud), void * ud, int n_tiles) {
        std::lock_guard<std::mutex> guard(launch_mu);
        ensure_started();
        if (n_tiles <= 0 || static_cast<size_t>(n_tiles) > ordered_cores.size()) {
            fprintf(stderr, "[spert_adapter] invalid native tile count %d for %zu cores\\n",
                    n_tiles, ordered_cores.size());
            return -1;
        }
        if (k1_env_flag_enabled("SPINE_K1_NATIVE_TCM")) {
            ensure_tcm_initialized(ordered_cores.size());
        } else {
            ensure_scratch_buffers(ordered_cores.size());
        }

        cpu_set_t prev_set;
        const bool restore_aff = !k1_env_flag_enabled("SPINE_K1_NO_PIN") &&
                                 pthread_getaffinity_np(pthread_self(), sizeof(prev_set), &prev_set) == 0;
        k1_pin_current_thread(ordered_cores[0]);

        k1_fast_barrier_init(&barrier_all, static_cast<uint32_t>(n_tiles));
        k1_fast_barrier_init(&barrier_ime, static_cast<uint32_t>(std::min(n_tiles, n_ime_cores)));
        done_remaining.store(static_cast<uint32_t>(n_tiles), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu);
            active_fn    = fn;
            active_ud    = ud;
            active_tiles = n_tiles;
            ++job_gen;
        }
        cv.notify_all();

        run_slot(0);
        if (done_remaining.fetch_sub(1, std::memory_order_acq_rel) > 1) {
            while (done_remaining.load(std::memory_order_acquire) != 0) {
                __asm__ volatile("pause" ::: "memory");
            }
        }

        if (restore_aff) {
            (void) pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
        }
        return 0;
    }
};

NativeHeteroPool & native_hetero_pool() {
    static NativeHeteroPool pool;
    return pool;
}

}  // namespace

static thread_local int64_t             t_ctx             = 0;
static thread_local k1_fast_barrier_t * t_fast_barrier    = nullptr;
static thread_local k1_fast_barrier_t * t_barrier_all     = nullptr;
static thread_local k1_fast_barrier_t * t_barrier_ime     = nullptr;
static thread_local void *              t_native_buf      = nullptr;
static thread_local long                t_native_buf_size = 0;
static thread_local bool                t_native_active   = false;

void NativeHeteroPool::run_slot(int slot) {
    const bool use_tcm = k1_env_flag_enabled("SPINE_K1_NATIVE_TCM");
    t_native_active   = true;
    if (use_tcm) {
        t_native_buf      = (static_cast<size_t>(slot) < tcm_buffers.size()) ? tcm_buffers[static_cast<size_t>(slot)] : nullptr;
        t_native_buf_size = t_native_buf ? tcm_buf_size : 0;
    } else {
        t_native_buf      = (static_cast<size_t>(slot) < scratch_buffers.size()) ? scratch_buffers[static_cast<size_t>(slot)] : nullptr;
        t_native_buf_size = t_native_buf ? kScratchBytes : 0;
    }
    t_barrier_all     = &barrier_all;
    t_barrier_ime     = &barrier_ime;
    t_fast_barrier    = t_barrier_all;
    active_fn(slot, active_tiles, active_ud);
    t_fast_barrier    = nullptr;
    t_barrier_all     = nullptr;
    t_barrier_ime     = nullptr;
    t_native_buf      = nullptr;
    t_native_buf_size = 0;
    t_native_active   = false;
}

extern "C" {

int spacemit_spert_native_pool_enabled(void) {
    return k1_env_flag_enabled("SPINE_K1_NATIVE_POOL") ? 1 : 0;
}

int spacemit_spert_max_native_cores(void) {
    auto & pool = native_hetero_pool();
    pool.ensure_topology();
    return static_cast<int>(pool.ordered_cores.size());
}

void spacemit_spert_set_active_group(int use_ime_subset) {
    if (t_native_active) {
        t_fast_barrier = use_ime_subset ? t_barrier_ime : t_barrier_all;
    }
}

void spacemit_spert_grid_sync(void) {
    if (t_fast_barrier != nullptr) {
        k1_fast_barrier_wait(t_fast_barrier);
        return;
    }
    if (t_ctx) {
        // Whole-grid barrier: synchronize all tiles of this launch via the
        // spine-runtime C ABI.
        spine_ctx_sync(t_ctx);
    }
}

void * spacemit_spert_shared_buffer(long * out_size) {
    if (t_native_active) {
        if (out_size) {
            *out_size = t_native_buf_size;
        }
        return t_native_buf;
    }
    if (t_ctx) {
        spert::SharedBufferView v = spert::detail::ctx_shared_buffer();
        if (out_size) {
            *out_size = (long) v.size;
        }
        return v.data;
    }
    if (out_size) {
        *out_size = 0;
    }
    return nullptr;
}

struct graph_kernel_ctx {
    void (*fn)(int ith, int nth, void * ud);
    void *              user_data;
    int                 n_tiles;
    bool                use_fast_barrier;
    k1_fast_barrier_t   fast_barrier;
};

// C ABI kernel entry: void(int64_t ctx, void * function_args), invoked once per tile.
static void graph_kernel_wrapper(int64_t ctx, void * function_args) {
    graph_kernel_ctx * gk = (graph_kernel_ctx *) function_args;
    t_ctx = ctx;
    if (gk->use_fast_barrier) {
        t_fast_barrier = &gk->fast_barrier;
    }
    const int ith = (int) spine_grid(ctx, 0);
    gk->fn(ith, gk->n_tiles, gk->user_data);
    t_fast_barrier = nullptr;
    t_ctx = 0;
}''',
        'P5 adapter core',
    )

    if 'PersistentSpertStream' in adapter:
        adapter = replace_once(
            adapter,
            '''int spacemit_spert_launch_graph_kernel(void (*graph_kernel_fn)(int ith, int nth, void * user_data),
                                       void * user_data,
                                       int    n_tiles) {
    const auto & preferred_core_ids =
        ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;''',
            '''int spacemit_spert_launch_graph_kernel(void (*graph_kernel_fn)(int ith, int nth, void * user_data),
                                       void * user_data,
                                       int    n_tiles) {
    if (spacemit_spert_native_pool_enabled()) {
        return native_hetero_pool().launch(graph_kernel_fn, user_data, n_tiles);
    }

    const auto & preferred_core_ids =
        ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;''',
            'P5 adapter launch native hook (after P2)',
        )
        adapter = replace_once(
            adapter,
            '''    graph_kernel_ctx gk;
    gk.fn        = graph_kernel_fn;
    gk.user_data = user_data;
    gk.n_tiles   = n_tiles;''',
            '''    graph_kernel_ctx gk;
    gk.fn               = graph_kernel_fn;
    gk.user_data        = user_data;
    gk.n_tiles          = n_tiles;
    gk.use_fast_barrier = k1_env_flag_enabled("SPINE_K1_FAST_BARRIER");
    if (gk.use_fast_barrier) {
        k1_fast_barrier_init(&gk.fast_barrier, static_cast<uint32_t>(n_tiles));
    }''',
            'P5 adapter fast barrier setup (after P2)',
        )
    else:
        adapter = replace_once(
            adapter,
            '''int spacemit_spert_launch_graph_kernel(void (*graph_kernel_fn)(int ith, int nth, void * user_data),
                                       void * user_data,
                                       int    n_tiles) {
    // Acquire a fresh stream (checks out n_tiles AI cores from the SHM arbiter) per graph
    // compute and release it on return. Keeping a stream alive across calls would pin those
    // cores forever and starve other backends (e.g. the ONNX runtime used for multimodal
    // inference); scoping it to this call releases the cores between graph computes.
    const auto & preferred_core_ids =
        ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;''',
            '''int spacemit_spert_launch_graph_kernel(void (*graph_kernel_fn)(int ith, int nth, void * user_data),
                                       void * user_data,
                                       int    n_tiles) {
    if (spacemit_spert_native_pool_enabled()) {
        return native_hetero_pool().launch(graph_kernel_fn, user_data, n_tiles);
    }

    // Acquire a fresh stream (checks out n_tiles AI cores from the SHM arbiter) per graph
    // compute and release it on return. Keeping a stream alive across calls would pin those
    // cores forever and starve other backends (e.g. the ONNX runtime used for multimodal
    // inference); scoping it to this call releases the cores between graph computes.
    const auto & preferred_core_ids =
        ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;''',
            'P5 adapter launch native hook (standalone)',
        )
        adapter = replace_once(
            adapter,
            '''    graph_kernel_ctx gk;
    gk.fn        = graph_kernel_fn;
    gk.user_data = user_data;
    gk.n_tiles   = n_tiles;''',
            '''    graph_kernel_ctx gk;
    gk.fn               = graph_kernel_fn;
    gk.user_data        = user_data;
    gk.n_tiles          = n_tiles;
    gk.use_fast_barrier = k1_env_flag_enabled("SPINE_K1_FAST_BARRIER");
    if (gk.use_fast_barrier) {
        k1_fast_barrier_init(&gk.fast_barrier, static_cast<uint32_t>(n_tiles));
    }''',
            'P5 adapter fast barrier setup (standalone)',
        )

    out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp'] = adapter

    # 3. ggml-cpu.c: heterogeneous 4+4 dispatch in ggml_graph_compute_spert_kernel and 8-tile launch
    cpu_c = out['ggml/src/ggml-cpu/ggml-cpu.c']
    ime_helper = '''static inline bool spert_node_requires_ime(const struct ggml_tensor * node) {
    if (!node || (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const struct ggml_tensor * src0 = node->src[0];
    return src0 && src0->buffer &&
           src0->buffer->buft == ggml_backend_cpu_riscv64_spacemit_buffer_type() &&
           src0->extra != NULL;
}

'''
    if 'static int spert_next_compute_node(' in cpu_c:
        cpu_c = replace_once(
            cpu_c,
            '''        // Execute the operator (all ops go through here, including IME-accelerated ones)
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }''',
            '''        const int n_ai = (int) ggml_backend_cpu_riscv64_spacemit_num_prefer_cores();
        const int ime_nth = (n_ai > 0 && n_ai < nth) ? n_ai : nth;
        const bool is_ime = (ime_nth < nth) && spert_node_requires_ime(node);
        int n_fused = 0;

        if (is_ime) {
            if (ith < ime_nth) {
                params.nth = ime_nth;
                spacemit_spert_set_active_group(1);
                ggml_compute_forward(&params, node);
                spacemit_spert_set_active_group(0);
                params.nth = nth;
            }
        } else {
            // Execute the operator (all ops go through here, including IME-accelerated ones)
            n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
            if (n_fused > 0) {
                node_n += n_fused;
            } else {
                ggml_compute_forward(&params, node);
            }
        }''',
            'P5 ggml-cpu.c hetero exec (after P1)',
        )
        cpu_c = replace_once(
            cpu_c,
            'static int spert_next_compute_node(',
            ime_helper + 'static int spert_next_compute_node(',
            'P5 ggml-cpu.c ime helper (after P1)',
        )
        cpu_c = replace_once(
            cpu_c,
            '        if (sync_elide && spert_span_is_stateless(cgraph, start_n, node_n)) {',
            '        const bool next_is_ime = (ime_nth < nth) && spert_node_requires_ime(cgraph->nodes[next_n]);\n'
            '        if (sync_elide && !is_ime && !next_is_ime && spert_span_is_stateless(cgraph, start_n, node_n)) {',
            'P5 ggml-cpu.c preserve barrier around IME (after P1)',
        )
    else:
        cpu_c = replace_once(
            cpu_c,
            'static void ggml_graph_compute_spert_kernel(',
            ime_helper + 'static void ggml_graph_compute_spert_kernel(',
            'P5 ggml-cpu.c ime helper (standalone)',
        )
        cpu_c = replace_once(
            cpu_c,
            '''        // Execute the operator (all ops go through here, including IME-accelerated ones)
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }''',
            '''        const int n_ai = (int) ggml_backend_cpu_riscv64_spacemit_num_prefer_cores();
        const int ime_nth = (n_ai > 0 && n_ai < nth) ? n_ai : nth;
        const bool is_ime = (ime_nth < nth) && spert_node_requires_ime(node);

        if (is_ime) {
            if (ith < ime_nth) {
                params.nth = ime_nth;
                spacemit_spert_set_active_group(1);
                ggml_compute_forward(&params, node);
                spacemit_spert_set_active_group(0);
                params.nth = nth;
            }
        } else {
            // Execute the operator (all ops go through here, including IME-accelerated ones)
            const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
            if (n_fused > 0) {
                node_n += n_fused;
            } else {
                ggml_compute_forward(&params, node);
            }
        }''',
            'P5 ggml-cpu.c hetero exec (standalone)',
        )

    cpu_c = replace_once(
        cpu_c,
        '''        const int n_ai_cores = (int)ggml_backend_cpu_riscv64_spacemit_num_prefer_cores();
        const int n_tiles    = (n_ai_cores > 0 && n_ai_cores < n_threads) ? n_ai_cores : n_threads;''',
        '''        const int n_max_cores = spacemit_spert_native_pool_enabled()
            ? spacemit_spert_max_native_cores()
            : (int)ggml_backend_cpu_riscv64_spacemit_num_prefer_cores();
        const int n_tiles     = (n_max_cores > 0 && n_max_cores < n_threads) ? n_max_cores : n_threads;''',
        'P5 ggml-cpu.c launch n_tiles',
    )
    out['ggml/src/ggml-cpu/ggml-cpu.c'] = cpu_c

    # 4. spine-k1-local-attention.h: allow nth==8 when SPINE_K1_NATIVE_POOL=1
    attn_h = out['ggml/src/ggml-cpu/spine-k1-local-attention.h']
    attn_h = replace_once(
        attn_h,
        'return !p->use_ref && p->nth == 4 &&\n'
        '        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&',
        'return !p->use_ref && (p->nth == 4 || (spine_k1_flag("SPINE_K1_NATIVE_POOL") && p->nth == 8)) &&\n'
        '        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&',
        'P5 attn.h f16 nth==8',
    )
    if 'spine_k1_fa_q8_shape' in attn_h:
        attn_h = replace_once(
            attn_h,
            'return !p->use_ref && p->nth == 4 &&\n'
            '        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&',
            'return !p->use_ref && (p->nth == 4 || (spine_k1_flag("SPINE_K1_NATIVE_POOL") && p->nth == 8)) &&\n'
            '        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&',
            'P5 attn.h q8 nth==8',
        )
    out['ggml/src/ggml-cpu/spine-k1-local-attention.h'] = attn_h

    # 5. ops.cpp: allow B1 GQA decode on 8 threads when SPINE_K1_NATIVE_POOL=1
    ops_cpp = out['ggml/src/ggml-cpu/ops.cpp']
    if 'const int64_t split_kv_min =' in ops_cpp:
        ops_cpp = replace_once(
            ops_cpp,
            'const int64_t split_kv_min = (gqa_v2 && requested_b && !requested_a && nek2 < nth) ? 64 : 512;',
            'const int64_t split_kv_min = ((gqa_v2 || spine_k1_flag("SPINE_K1_NATIVE_POOL")) && requested_b && !requested_a && nek2 < nth) ? 64 : 512;',
            'P5 ops.cpp split_kv_min (after P3)',
        )
        ops_cpp = replace_once(
            ops_cpp,
            '''    if (spine_k1_flag("SPINE_K1_FA_GQA") && !spine_k1_flag("SPINE_K1_FA_DECODE") &&
            spine_k1_fa_shape(params, dst) && neq2 == 4*nek2 &&
            (use_split_kv_path || nek2 >= nth)) {''',
            '''    if (spine_k1_flag("SPINE_K1_FA_GQA") && !spine_k1_flag("SPINE_K1_FA_DECODE") &&
            spine_k1_fa_shape(params, dst) && neq2 == 4*nek2 &&
            (use_split_kv_path || nek2 >= nth || spine_k1_flag("SPINE_K1_NATIVE_POOL"))) {''',
            'P5 ops.cpp B1 short nek1 (after P3)',
        )
    else:
        ops_cpp = replace_once(
            ops_cpp,
            'const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;',
            'const int64_t split_kv_min = (spine_k1_flag("SPINE_K1_NATIVE_POOL") && nek2 < nth) ? 64 : 512;\n'
            '    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= split_kv_min;',
            'P5 ops.cpp split_kv_min (standalone)',
        )
        ops_cpp = replace_once(
            ops_cpp,
            '''    if (spine_k1_flag("SPINE_K1_FA_GQA") && !spine_k1_flag("SPINE_K1_FA_DECODE") &&
            spine_k1_fa_shape(params, dst) && neq2 == 4*nek2 &&
            (use_split_kv_path || nek2 >= nth)) {''',
            '''    if (spine_k1_flag("SPINE_K1_FA_GQA") && !spine_k1_flag("SPINE_K1_FA_DECODE") &&
            spine_k1_fa_shape(params, dst) && neq2 == 4*nek2 &&
            (use_split_kv_path || nek2 >= nth || spine_k1_flag("SPINE_K1_NATIVE_POOL"))) {''',
            'P5 ops.cpp B1 short nek1 (standalone)',
        )
    if 'const bool q8_split_kv =' in ops_cpp:
        ops_cpp = replace_once(
            ops_cpp,
            'if (q8_split_kv || nek2 >= nth) {',
            'if (q8_split_kv || nek2 >= nth || spine_k1_flag("SPINE_K1_NATIVE_POOL")) {',
            'P5 ops.cpp q8 short nek1',
        )
    out['ggml/src/ggml-cpu/ops.cpp'] = ops_cpp

    # 6. rvv_kernels.cpp: allow G=1 when nth==8 for 2B (neq2==8) wide_gqa prefill
    rvv_cpp = out['ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp']
    rvv_cpp = replace_once(
        rvv_cpp,
        '''    int64_t G = 0;
    if (rk2 % 4 == 0 && (neq2 / 4) * neq3 >= nth) {
        G = 4;
    } else if (rk2 % 2 == 0 && (neq2 / 2) * neq3 >= nth) {
        G = 2;
    } else {
        return false;
    }''',
        '''    int64_t G = 0;
    if (rk2 % 4 == 0 && (neq2 / 4) * neq3 >= nth) {
        G = 4;
    } else if (rk2 % 2 == 0 && (neq2 / 2) * neq3 >= nth) {
        G = 2;
    } else if (neq2 * neq3 >= nth) {
        G = 1;
    } else {
        return false;
    }''',
        'P5 rvv_kernels.cpp G=1 for 8 threads',
    )
    out['ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp'] = rvv_cpp

    return out


def apply_p6(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)
    ime_cpp = out['ggml/src/ggml-cpu/spacemit/ime.cpp']
    ime_cpp = replace_once(
        ime_cpp,
        'thread_local TLSContext tls_context;',
        '''thread_local TLSContext tls_context;

struct alignas(64) k1_tcm_pair_barrier_t {
    alignas(64) std::atomic<uint32_t> arrived { 0 };
    alignas(64) std::atomic<uint32_t> phase { 0 };
};

static k1_tcm_pair_barrier_t g_k1_tcm_pair_barriers[8];

static inline void k1_tcm_pair_wait(int pair_idx) {
    k1_tcm_pair_barrier_t & b = g_k1_tcm_pair_barriers[pair_idx & 7];
    const uint32_t p = b.phase.load(std::memory_order_relaxed);
    if (b.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == 2) {
        b.arrived.store(0, std::memory_order_relaxed);
        b.phase.store(p + 1, std::memory_order_release);
    } else {
        while (b.phase.load(std::memory_order_acquire) == p) {
            __asm__ volatile("pause" ::: "memory");
        }
    }
}''',
        'P6 ime.cpp pair barrier',
    )

    ime_cpp = replace_once(
        ime_cpp,
        '''            const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);

            const int64_t ni0     = (int64_t) ith * NB_COLS;
            const bool    active0 = ni0 < gemm_n;
            const int64_t nb0     = active0 ? std::min(gemm_n - ni0, (int64_t) NB_COLS) : 0;

            if (ith % 2 == 0 && active0) {
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                nb0 * row_stride_b);
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
            }

            if (has_pair) {
                spine_barrier_wait(cur_barrier);
            }

            if (ith % 2 != 0 && active0) {
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                nb0 * row_stride_b);
            }

            const int64_t base_start = (int64_t) (ith & ~1) * NB_COLS;
            const int64_t lane_off   = (int64_t) (ith & 1) * NB_COLS;
            for (int64_t base = base_start; base < gemm_n; base += NB_COLS * nth) {
                const int64_t ni      = base + lane_off;
                const bool    active  = ni < gemm_n;
                const int64_t nb_real = active ? std::min(gemm_n - ni, (int64_t) NB_COLS) : 0;

                if (has_pair && ith % 2 != 0) {
                    spine_barrier_wait(cur_barrier);
                }

                if (active) {
                    int64_t rows_remaining = gemm_m;
                    float * c_blk          = output + ni;
                    auto *  a_row_cur      = a_row;

                    while (rows_remaining > 0) {
                        auto rows_handled = gemm_kernel(b_blk_len, a_row_cur, b_col, b_col_zp, c_blk, rows_remaining,
                                                        nb_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row_cur += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }

                if (has_pair && ith % 2 == 0) {
                    spine_barrier_wait(cur_barrier);
                }

                const int64_t next_ni = ni + NB_COLS * nth;
                if (next_ni < gemm_n) {
                    const int64_t next_nb = std::min(gemm_n - next_ni, (int64_t) NB_COLS);
                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + next_ni * row_stride_b,
                                                    next_nb * row_stride_b);
                }
            }''',
        '''            static const int tcm_tile_mult = [] {
                const char * value = std::getenv("SPINE_K1_TCM_TILE_MULT");
                if (value && (value[0] == '1' || value[0] == '2' || value[0] == '4') && value[1] == '\\0') {
                    return value[0] - '0';
                }
                return 1;
            }();
            static const bool tcm_fast_barrier = [] {
                const char * value = std::getenv("SPINE_K1_TCM_FAST_BARRIER");
                return value && value[0] == '1' && value[1] == '\\0';
            }();

            int64_t tcm_tile_cols = NB_COLS;
            if (tcm_tile_mult > 1) {
                const int64_t cand_wsize = per_nb_cols_wsize * tcm_tile_mult;
                if ((gemm_workspace_size + cand_wsize) <= tcm_buffer_size) {
                    tcm_tile_cols = (int64_t) NB_COLS * tcm_tile_mult;
                } else if (cand_wsize <= tcm_buffer_size) {
                    a_row         = quant_a_buffer;
                    b_col         = reinterpret_cast<uint8_t *>(tcm_buffer);
                    b_col_zp      = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;
                    tcm_tile_cols = (int64_t) NB_COLS * tcm_tile_mult;
                }
            }

            const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);

            const int64_t ni0     = (int64_t) ith * tcm_tile_cols;
            const bool    active0 = ni0 < gemm_n;
            const int64_t nb0     = active0 ? std::min(gemm_n - ni0, tcm_tile_cols) : 0;

            if (ith % 2 == 0 && active0) {
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                nb0 * row_stride_b);
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
            }

            if (has_pair) {
                if (tcm_fast_barrier) {
                    k1_tcm_pair_wait(ith >> 1);
                } else {
                    spine_barrier_wait(cur_barrier);
                }
            }

            if (ith % 2 != 0 && active0) {
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                nb0 * row_stride_b);
            }

            const int64_t base_start = (int64_t) (ith & ~1) * tcm_tile_cols;
            const int64_t lane_off   = (int64_t) (ith & 1) * tcm_tile_cols;
            for (int64_t base = base_start; base < gemm_n; base += tcm_tile_cols * nth) {
                const int64_t ni      = base + lane_off;
                const bool    active  = ni < gemm_n;
                const int64_t nb_real = active ? std::min(gemm_n - ni, tcm_tile_cols) : 0;

                if (has_pair && ith % 2 != 0) {
                    if (tcm_fast_barrier) {
                        k1_tcm_pair_wait(ith >> 1);
                    } else {
                        spine_barrier_wait(cur_barrier);
                    }
                }

                if (active) {
                    int64_t rows_remaining = gemm_m;
                    float * c_blk          = output + ni;
                    auto *  a_row_cur      = a_row;

                    while (rows_remaining > 0) {
                        auto rows_handled = gemm_kernel(b_blk_len, a_row_cur, b_col, b_col_zp, c_blk, rows_remaining,
                                                        nb_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row_cur += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }

                if (has_pair && ith % 2 == 0) {
                    if (tcm_fast_barrier) {
                        k1_tcm_pair_wait(ith >> 1);
                    } else {
                        spine_barrier_wait(cur_barrier);
                    }
                }

                const int64_t next_ni = ni + tcm_tile_cols * nth;
                if (next_ni < gemm_n) {
                    const int64_t next_nb = std::min(gemm_n - next_ni, tcm_tile_cols);
                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + next_ni * row_stride_b,
                                                    next_nb * row_stride_b);
                }
            }''',
        'P6 ime.cpp tcm staging',
    )
    out['ggml/src/ggml-cpu/spacemit/ime.cpp'] = ime_cpp
    return out


CANDIDATES = (
    ('P1-rvv-fused-norms-and-sync-elision', apply_p1),
    ('P2-spert-persistent-stream', apply_p2),
    ('P3-b1r2-rvv-decode-gqa-v2', apply_p3),
    ('P4-wide-rvv-q8-kv-attention', apply_p4),
    ('P5-k1-hetero-native-runtime', apply_p5),
    ('P6-k1-tcm-gemm-staging', apply_p6),
)


def apply_merged_defaults(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)

    defaults_h = out['ggml/include/spine-k1-defaults.h']
    defaults_h = replace_once(
        defaults_h,
        '''#pragma once
// Fixed K1 defaults from the measured selection.
#define SPINE_K1_DEFAULT_MASK 3
#define SPINE_K1_DEFAULT_C1 3
#define SPINE_K1_DEFAULT_C2 0
#define SPINE_K1_DEFAULT_B1 1
#define SPINE_K1_DEFAULT_THREADS 4
#define SPINE_K1_DEFAULT_BATCH 32
#define SPINE_K1_DEFAULT_CONTEXT 12288
''',
        '''#pragma once
// Fixed K1 defaults from the measured selection.
#define SPINE_K1_DEFAULT_MASK 3
#define SPINE_K1_DEFAULT_C1 3
#define SPINE_K1_DEFAULT_C2 0
#define SPINE_K1_DEFAULT_B1 1
#define SPINE_K1_DEFAULT_THREADS 8
#define SPINE_K1_DEFAULT_BATCH 32
#define SPINE_K1_DEFAULT_CONTEXT 12288
#define SPINE_K1_DEFAULT_FUSE_V2 1
#define SPINE_K1_DEFAULT_SYNC_ELIDE 1
#define SPINE_K1_DEFAULT_FA_GQA_V2 1
#define SPINE_K1_DEFAULT_NATIVE_POOL 1
#define SPINE_K1_DEFAULT_NATIVE_TCM 1
#define SPINE_K1_DEFAULT_GEMM_ROUTE 1
#define SPINE_K1_DEFAULT_TCM_FAST_BARRIER 1
#define SPINE_K1_DEFAULT_TCM_TILE_MULT 2
''',
        'merged defaults header',
    )
    out['ggml/include/spine-k1-defaults.h'] = defaults_h

    attention_h = out['ggml/src/ggml-cpu/spine-k1-local-attention.h']
    attention_h = replace_once(
        attention_h,
        '''static bool spine_k1_flag(const char * name) {
    const char * value = getenv(name);
    if (value) return strcmp(value, "1") == 0;
    if (strcmp(name, "SPINE_K1_FA_GQA") == 0) return SPINE_K1_DEFAULT_B1;
    if (strcmp(name, "SPINE_GDN_PREFILL") == 0) return SPINE_K1_DEFAULT_C2;
    if (strcmp(name, "SPINE_K1_GDN_REVISION") == 0) return SPINE_K1_DEFAULT_C2;
    return false;
}''',
        '''static bool spine_k1_flag(const char * name) {
    const char * value = getenv(name);
    if (value) return strcmp(value, "1") == 0;
    if (strcmp(name, "SPINE_K1_FA_GQA") == 0) return SPINE_K1_DEFAULT_B1;
    if (strcmp(name, "SPINE_GDN_PREFILL") == 0) return SPINE_K1_DEFAULT_C2;
    if (strcmp(name, "SPINE_K1_GDN_REVISION") == 0) return SPINE_K1_DEFAULT_C2;
    if (strcmp(name, "SPINE_K1_FUSE_V2") == 0) return SPINE_K1_DEFAULT_FUSE_V2;
    if (strcmp(name, "SPINE_K1_FA_GQA_V2") == 0) return SPINE_K1_DEFAULT_FA_GQA_V2;
    if (strcmp(name, "SPINE_K1_NATIVE_POOL") == 0) return SPINE_K1_DEFAULT_NATIVE_POOL;
    return false;
}''',
        'merged spine_k1_flag defaults',
    )
    out['ggml/src/ggml-cpu/spine-k1-local-attention.h'] = attention_h

    cpu_c = out['ggml/src/ggml-cpu/ggml-cpu.c']
    cpu_c = replace_once(
        cpu_c,
        '''#include "ggml.h"
#include "common.h"''',
        '''#include "ggml.h"
#include "common.h"
#include "spine-k1-defaults.h"''',
        'merged ggml-cpu.c defaults include',
    )
    cpu_c = replace_once(
        cpu_c,
        '''static inline int spine_k1_c_flag(const char * name) {
    const char * v = getenv(name);
    return v && v[0] == '1' && v[1] == '\\0';
}''',
        '''static inline int spine_k1_c_flag(const char * name) {
    const char * v = getenv(name);
    if (v) return v[0] == '1' && v[1] == '\\0';
    if (strcmp(name, "SPINE_K1_FUSE_V2") == 0) return SPINE_K1_DEFAULT_FUSE_V2;
    if (strcmp(name, "SPINE_K1_SYNC_ELIDE") == 0) return SPINE_K1_DEFAULT_SYNC_ELIDE;
    return 0;
}''',
        'merged spine_k1_c_flag defaults',
    )
    out['ggml/src/ggml-cpu/ggml-cpu.c'] = cpu_c

    adapter = out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp']
    adapter = replace_once(
        adapter,
        '''#include "spert_abi.h"
#include "spert_engine.hpp"''',
        '''#include "spert_abi.h"
#include "spert_engine.hpp"
#include "spine-k1-defaults.h"''',
        'merged adapter includes',
    )
    adapter = replace_once(
        adapter,
        '''bool k1_env_flag_enabled(const char * name) {
    const char * v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\\0';
}''',
        '''bool k1_env_flag_enabled(const char * name) {
    const char * v = std::getenv(name);
    if (v) return v[0] == '1' && v[1] == '\\0';
    if (std::strcmp(name, "SPINE_K1_NATIVE_POOL") == 0) return SPINE_K1_DEFAULT_NATIVE_POOL;
    if (std::strcmp(name, "SPINE_K1_NATIVE_TCM") == 0) return SPINE_K1_DEFAULT_NATIVE_TCM;
    return false;
}''',
        'merged k1_env_flag_enabled defaults',
    )
    out['ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp'] = adapter

    ime_cpp = out['ggml/src/ggml-cpu/spacemit/ime.cpp']
    ime_cpp = replace_once(
        ime_cpp,
        '#include "ime.h"',
        '#include "ime.h"\n#include "spine-k1-defaults.h"',
        'merged ime.cpp defaults include',
    )
    ime_cpp = replace_once(
        ime_cpp,
        '''        static const int k1_route = [] {
            const char * value = std::getenv("SPINE_K1_GEMM_ROUTE");
            return value && value[0] >= '0' && value[0] <= '3' && value[1] == '\\0'
                       ? value[0] - '0' : 3;
        }();''',
        '''        static const int k1_route = [] {
            const char * value = std::getenv("SPINE_K1_GEMM_ROUTE");
            if (value && value[0] >= '0' && value[0] <= '3' && value[1] == '\\0') {
                return value[0] - '0';
            }
            const char * native_pool = std::getenv("SPINE_K1_NATIVE_POOL");
            const bool   native_on   = native_pool ? (native_pool[0] == '1' && native_pool[1] == '\\0')
                                                   : (SPINE_K1_DEFAULT_NATIVE_POOL != 0);
            return native_on ? SPINE_K1_DEFAULT_GEMM_ROUTE : 3;
        }();''',
        'merged ime.cpp k1_route default',
    )
    ime_cpp = replace_once(
        ime_cpp,
        '''            static const int tcm_tile_mult = [] {
                const char * value = std::getenv("SPINE_K1_TCM_TILE_MULT");
                if (value && (value[0] == '1' || value[0] == '2' || value[0] == '4') && value[1] == '\\0') {
                    return value[0] - '0';
                }
                return 1;
            }();
            static const bool tcm_fast_barrier = [] {
                const char * value = std::getenv("SPINE_K1_TCM_FAST_BARRIER");
                return value && value[0] == '1' && value[1] == '\\0';
            }();''',
        '''            static const int tcm_tile_mult = [] {
                const char * value = std::getenv("SPINE_K1_TCM_TILE_MULT");
                if (value && (value[0] == '1' || value[0] == '2' || value[0] == '4') && value[1] == '\\0') {
                    return value[0] - '0';
                }
                return SPINE_K1_DEFAULT_TCM_TILE_MULT;
            }();
            static const bool tcm_fast_barrier = [] {
                const char * value = std::getenv("SPINE_K1_TCM_FAST_BARRIER");
                if (value) {
                    return value[0] == '1' && value[1] == '\\0';
                }
                return SPINE_K1_DEFAULT_TCM_FAST_BARRIER != 0;
            }();''',
        'merged ime.cpp tcm staging defaults',
    )
    out['ggml/src/ggml-cpu/spacemit/ime.cpp'] = ime_cpp
    return out

    return out


def make_unified_diff(base: dict[str, str], patched: dict[str, str]) -> str:
    chunks: list[str] = []
    for rel in sorted(base):
        if base[rel] == patched[rel]:
            continue
        diff_lines = difflib.unified_diff(
            base[rel].splitlines(keepends=True),
            patched[rel].splitlines(keepends=True),
            fromfile=f'a/{rel}',
            tofile=f'b/{rel}',
        )
        chunks.append(''.join(diff_lines))
    return ''.join(chunks)


def verify_patch_applies(base: dict[str, str], patch_text: str, expected: dict[str, str], name: str) -> None:
    with tempfile.TemporaryDirectory(prefix='finals-patch-check-') as tmp:
        root = Path(tmp)
        for rel, content in base.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding='utf-8')
        subprocess.run(
            ['patch', '-p1', '--batch', '--forward'],
            input=patch_text,
            text=True,
            cwd=root,
            check=True,
            capture_output=True,
        )
        for rel, exp_content in expected.items():
            actual = (root / rel).read_text(encoding='utf-8')
            if actual != exp_content:
                raise ValueError(f'{name}: patched {rel} does not match expected content')


def load_and_verify_base(source: Path) -> dict[str, str]:
    if not source.is_dir():
        raise FileNotFoundError(f'source directory missing: {source}')
    base: dict[str, str] = {}
    for rel, expected_sha in BASE_FILES.items():
        path = source / rel
        if not path.is_file():
            raise FileNotFoundError(f'missing base file: {path}')
        raw = path.read_bytes()
        actual_sha = sha256_bytes(raw)
        if actual_sha != expected_sha:
            raise ValueError(f'{rel}: sha256 {actual_sha} != expected {expected_sha}')
        base[rel] = raw.decode('utf-8')
    return base


def generate(source: Path, dest: Path) -> dict:
    base = load_and_verify_base(source)
    dest.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {
        'base_source_commit': 'k1-final-20261128-r1',
        'base_files_sha256': BASE_FILES,
        'patches': {},
    }

    combined = dict(base)
    for name, fn in CANDIDATES:
        patched = fn(base)
        patch_text = make_unified_diff(base, patched)
        verify_patch_applies(base, patch_text, patched, name)
        patch_path = dest / f'{name}.patch'
        patch_path.write_text(patch_text, encoding='utf-8')

        changed_files = {
            rel: {
                'before_sha256': BASE_FILES[rel],
                'after_sha256': sha256_bytes(patched[rel].encode('utf-8')),
            }
            for rel in sorted(base)
            if base[rel] != patched[rel]
        }
        manifest = {
            'name': name,
            'patch_file': patch_path.name,
            'patch_sha256': sha256_bytes(patch_text.encode('utf-8')),
            'files': changed_files,
        }
        (dest / f'{name}.manifest.json').write_text(
            json.dumps(manifest, indent=2) + '\n', encoding='utf-8'
        )
        index['patches'][name] = manifest
        combined = fn(combined)

    combined_name = 'combined-finals-r1'
    combined_patch = make_unified_diff(base, combined)
    verify_patch_applies(base, combined_patch, combined, combined_name)
    combined_path = dest / f'{combined_name}.patch'
    combined_path.write_text(combined_patch, encoding='utf-8')
    combined_manifest = {
        'name': combined_name,
        'patch_file': combined_path.name,
        'patch_sha256': sha256_bytes(combined_patch.encode('utf-8')),
        'files': {
            rel: {
                'before_sha256': BASE_FILES[rel],
                'after_sha256': sha256_bytes(combined[rel].encode('utf-8')),
            }
            for rel in sorted(base)
            if base[rel] != combined[rel]
        },
    }
    (dest / f'{combined_name}.manifest.json').write_text(
        json.dumps(combined_manifest, indent=2) + '\n', encoding='utf-8'
    )
    index['patches'][combined_name] = combined_manifest

    merged = apply_merged_defaults(combined)
    merged_name = 'merged-finals-r1'
    merged_patch = make_unified_diff(base, merged)
    verify_patch_applies(base, merged_patch, merged, merged_name)
    merged_path = dest / f'{merged_name}.patch'
    merged_path.write_text(merged_patch, encoding='utf-8')
    merged_manifest = {
        'name': merged_name,
        'patch_file': merged_path.name,
        'patch_sha256': sha256_bytes(merged_patch.encode('utf-8')),
        'files': {
            rel: {
                'before_sha256': BASE_FILES[rel],
                'after_sha256': sha256_bytes(merged[rel].encode('utf-8')),
            }
            for rel in sorted(base)
            if base[rel] != merged[rel]
        },
    }
    (dest / f'{merged_name}.manifest.json').write_text(
        json.dumps(merged_manifest, indent=2) + '\n', encoding='utf-8'
    )
    index['patches'][merged_name] = merged_manifest
    (dest / 'index.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE, help='r1 源码目录')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT, help='补丁输出目录')
    args = parser.parse_args()
    result = generate(args.source.resolve(), args.out.resolve())
    for name, info in result['patches'].items():
        print(f"{name}: {info['patch_sha256']} ({len(info['files'])} files)")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
