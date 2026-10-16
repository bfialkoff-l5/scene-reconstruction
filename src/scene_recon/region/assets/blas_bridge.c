/* Isolated LP64 symbol bridge. Do not preload an ILP64 NumPy BLAS. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdatomic.h>
#ifndef REGION_BLAS_PROVIDER
#error REGION_BLAS_PROVIDER must identify the pinned provider
#endif
_Static_assert(sizeof(int)==4,"BLAS bridge requires LP64 32bit Fortran integers");
static void (*gemm)(const char*,const char*,const int*,const int*,const int*,const double*,const double*,const int*,const double*,const int*,const double*,double*,const int*);
static void (*syrk)(const char*,const char*,const int*,const int*,const double*,const double*,const int*,const double*,double*,const int*);
static void (*trsm)(const char*,const char*,const char*,const char*,const int*,const int*,const double*,const double*,const int*,double*,const int*);
static _Atomic unsigned long counts[3];
static void fail(const char*message){fprintf(stderr,"region BLAS bridge: %s\n",message);_exit(127);}
__attribute__((constructor)) static void initialize(void){
  void *library=dlopen(REGION_BLAS_PROVIDER,RTLD_NOW|RTLD_LOCAL);
  if(!library)fail(dlerror());
  const char *(*config)(void)=dlsym(library,"scipy_openblas_get_config");
  void (*threads)(int)=dlsym(library,"scipy_openblas_set_num_threads");
  if(!config || !threads || !strstr(config(),"OpenBLAS") || strstr(config(),"USE64BITINT"))fail("provider is not validated LP64 OpenBLAS");
  threads(1);
  *(void**)(&gemm)=dlsym(library,"scipy_dgemm_");
  *(void**)(&syrk)=dlsym(library,"scipy_dsyrk_");
  *(void**)(&trsm)=dlsym(library,"scipy_dtrsm_");
  if(!gemm || !syrk || !trsm)fail("missing prefixed LP64 kernel");
}
__attribute__((destructor)) static void trace(void){
  const char*path=getenv("REGION_BLAS_TRACE_FILE");if(!path)return;
  FILE*f=fopen(path,"w");if(!f)return;
  fprintf(f,"{\"dgemm_\":%lu,\"dsyrk_\":%lu,\"dtrsm_\":%lu}\n",counts[0],counts[1],counts[2]);fclose(f);
}
void dgemm_(const char*a,const char*b,const int*m,const int*n,const int*k,const double*alpha,const double*A,const int*lda,const double*B,const int*ldb,const double*beta,double*C,const int*ldc){atomic_fetch_add(&counts[0],1);gemm(a,b,m,n,k,alpha,A,lda,B,ldb,beta,C,ldc);}
void dsyrk_(const char*u,const char*t,const int*n,const int*k,const double*alpha,const double*A,const int*lda,const double*beta,double*C,const int*ldc){atomic_fetch_add(&counts[1],1);syrk(u,t,n,k,alpha,A,lda,beta,C,ldc);}
void dtrsm_(const char*s,const char*u,const char*t,const char*d,const int*m,const int*n,const double*alpha,const double*A,const int*lda,double*B,const int*ldb){atomic_fetch_add(&counts[2],1);trsm(s,u,t,d,m,n,alpha,A,lda,B,ldb);}
