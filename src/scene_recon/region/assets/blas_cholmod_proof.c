#include <math.h>
#include <stdio.h>
#include <cholmod.h>
int main(void){
  const int n=512;cholmod_common common;cholmod_start(&common);common.supernodal=CHOLMOD_SUPERNODAL;
  cholmod_sparse*A=cholmod_allocate_sparse(n,n,n*(n+1)/2,1,1,-1,CHOLMOD_REAL,&common);
  int*p=A->p,*ix=A->i;double*values=A->x;int k=0;
  for(int col=0;col<n;col++){p[col]=k;for(int row=col;row<n;row++){ix[k]=row;values[k++]=row==col?n+1:1;}}p[n]=k;
  cholmod_factor*L=cholmod_analyze(A,&common);if(!cholmod_factorize(A,L,&common))return 2;
  cholmod_dense*b=cholmod_ones(n,1,CHOLMOD_REAL,&common);cholmod_dense*x=cholmod_solve(CHOLMOD_A,L,b,&common);
  if(!x)return 3;double error=0;for(int i=0;i<n;i++)error=fmax(error,fabs(((double*)x->x)[i]-1./(2*n)));
  printf("{\"dimension\":%d,\"max_solution_error\":%.17g,\"status\":%d}\n",n,error,common.status);
  cholmod_free_dense(&x,&common);cholmod_free_dense(&b,&common);cholmod_free_factor(&L,&common);cholmod_free_sparse(&A,&common);cholmod_finish(&common);
  return error<1e-12?0:4;
}
