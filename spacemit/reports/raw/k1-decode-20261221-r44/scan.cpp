#include <riscv_vector.h>
#include <algorithm>
#include <vector>
#include <array>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <unistd.h>
constexpr int width=64, half=16, block=32, count=384, blocks=80, rounds=7, cores=4;
struct alignas(64) Tile { _Float16 scale[width]; int8_t q[half][width]; };
struct A { float scale; int8_t q[block]; };
using Fun=void(*)(const Tile *,const A *,const int16_t *,float *,int,int,int);
__attribute__((noinline)) void signed0(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(0, width);
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vsra_vx_i8m2(__riscv_vsll_vx_i8m2(pair, 4, width), 4, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfmacc_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(dot, width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void signed2(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(0, width);
            #pragma GCC unroll 2
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vsra_vx_i8m2(__riscv_vsll_vx_i8m2(pair, 4, width), 4, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void signed4(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(0, width);
            #pragma GCC unroll 4
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vsra_vx_i8m2(__riscv_vsll_vx_i8m2(pair, 4, width), 4, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void signed8(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(0, width);
            #pragma GCC unroll 8
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vsra_vx_i8m2(__riscv_vsll_vx_i8m2(pair, 4, width), 4, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void bias0(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(correction[b], width);
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vand_vx_i8m2(pair, 15, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void bias2(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(correction[b], width);
            #pragma GCC unroll 2
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vand_vx_i8m2(pair, 15, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void bias4(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(correction[b], width);
            #pragma GCC unroll 4
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vand_vx_i8m2(pair, 15, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
__attribute__((noinline)) void bias8(const Tile * tiles,const A * local,const int16_t * correction,float * result,int start,int cnt,int depth) {
    for (int i = start; i < start + cnt; ++i) {
        auto y = __riscv_vfmv_v_f_f32m8(0.f, width);
        for (int b = 0; b < depth; ++b) {
            const Tile &w = tiles[i * depth + b];
            auto dot = __riscv_vmv_v_x_i16m4(correction[b], width);
            #pragma GCC unroll 8
            for (int j = 0; j < half; ++j) {
                const auto pair = __riscv_vle8_v_i8m2(w.q[j], width);
                const auto lo = __riscv_vand_vx_i8m2(pair, 15, width);
                const auto hi = __riscv_vsra_vx_i8m2(pair, 4, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j], lo, width);
                dot = __riscv_vwmacc_vx_i16m4(dot, local[b].q[j+half], hi, width);
            }
            auto scale = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w.scale, width), width), local[b].scale, width);
            y = __riscv_vfnmsac_vv_f32m8(y, __riscv_vfwcvt_f_x_v_f32m8(__riscv_vneg_v_i16m4(dot, width), width), scale, width);
        }
        __riscv_vse32_v_f32m8(result + i*width, y, width);
    }
}
int main(int argc,char ** argv) {
    if (argc!=2) return 1;
    Fun kernel=nullptr;
    if(!std::strcmp(argv[1],"signed0")) kernel=signed0;
    if(!std::strcmp(argv[1],"signed2")) kernel=signed2;
    if(!std::strcmp(argv[1],"signed4")) kernel=signed4;
    if(!std::strcmp(argv[1],"signed8")) kernel=signed8;
    if(!std::strcmp(argv[1],"bias0")) kernel=bias0;
    if(!std::strcmp(argv[1],"bias2")) kernel=bias2;
    if(!std::strcmp(argv[1],"bias4")) kernel=bias4;
    if(!std::strcmp(argv[1],"bias8")) kernel=bias8;
    if (!kernel) return 2;
    const bool biased=argv[1][0]=='b';
    std::vector<Tile> tiles(count*blocks);
    std::array<A,blocks> input;
    int16_t correction[blocks]={};
    std::vector<float> reference(count*width,0),out(count*width,0);
    uint32_t seed=42;
    auto next=[&](){seed=1664525u*seed+1013904223u;return seed>>16;};
    for(int b=0;b<blocks;++b){
        auto & a=input[b];
        a.scale=1.f/128;
        for(int j=0;j<block;++j){
            a.q[j]=int(next()%255)-127;
            if(j<half)correction[b]-=8*a.q[j];
        }
    }
    for(int i=0;i<count;++i)for(int b=0;b<blocks;++b){
        Tile & t=tiles[i*blocks+b];
        for(int c=0;c<width;++c)t.scale[c]=float(next()%4+1)/128;
        int sum[width]={};
        for(int j=0;j<half;++j)for(int c=0;c<width;++c){
            unsigned q=next()&255;
            t.q[j][c]=int8_t(q^(biased?0x80:0x88));
            sum[c]+=(int(q&15)-8)*input[b].q[j]+(int(q>>4)-8)*input[b].q[j+half];
        }
        for(int c=0;c<width;++c)reference[i*width+c]+=input[b].scale*float(t.scale[c])*sum[c];
    }
    std::thread threads[cores];
    long long ns[rounds];
    pthread_barrier_t sync;
    if(pthread_barrier_init(&sync,nullptr,cores))return 3;
    auto now=[](){timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000000000LL+ts.tv_nsec;};
    for(int r=0;r<cores;++r)threads[r]=std::thread([&,r](){
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(r+cores,&mask);
        if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask))_exit(4);
        for(int iter=-1;iter<rounds;++iter){
            pthread_barrier_wait(&sync);
            if(!r&&iter>=0)ns[iter]=now();
            pthread_barrier_wait(&sync);
            kernel(tiles.data(),input.data(),correction,out.data(),r*count/cores,count/cores,blocks);
            pthread_barrier_wait(&sync);
            if(!r&&iter>=0)ns[iter]=now()-ns[iter];
        }
    });
    for(auto & th:threads)th.join();
    int errors=0;
    for(int i=0;i<count*width;++i)errors+=reference[i]!=out[i];
    std::printf("{\"arm\":\"%s\",\"checked\":%d,\"errors\":%d,\"ns\":[",argv[1],count*width,errors);
    for(int i=0;i<rounds;++i)std::printf("%s%lld",i?",":"",ns[i]);
    std::puts("]}");
    return errors!=0;
}
