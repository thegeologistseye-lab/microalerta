// Cauces desde el modelo de elevación: relleno por prioridad (Barnes) + acumulación D8. Entrada: float32 filas x columnas.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
typedef struct{float z;int i;}N; static N*h;static long n=0;
static void push(float z,int i){long k=n++;while(k){long p=(k-1)/2;if(h[p].z<=z)break;h[k]=h[p];k=p;}h[k].z=z;h[k].i=i;}
static N pop(){N r=h[0],l=h[--n];long k=0;for(;;){long c=2*k+1;if(c>=n)break;if(c+1<n&&h[c+1].z<h[c].z)c++;if(h[c].z>=l.z)break;h[k]=h[c];k=c;}h[k]=l;return r;}
int main(int a,char**v){int R=atoi(v[2]),C=atoi(v[3]);long T=(long)R*C;float*z=malloc(T*4);FILE*f=fopen(v[1],"rb");if(fread(z,4,T,f)!=(size_t)T)return 1;fclose(f);
 h=malloc(T*sizeof(N));char*u=calloc(T,1);int*d=malloc(T*4),*o=malloc(T*4);float*A=malloc(T*4);long m=0;
 int dr[8]={0,0,1,-1,1,1,-1,-1},dc[8]={1,-1,0,0,1,-1,1,-1};
 for(long i=0;i<T;i++){int r=i/C,c=i%C;d[i]=-1;A[i]=1;if(z[i]<=0||!r||!c||r==R-1||c==C-1){u[i]=1;push(z[i]<=0?0:z[i],i);}}
 while(n){N p=pop();int i=p.i,r=i/C,c=i%C;o[m++]=i;for(int k=0;k<8;k++){int y=r+dr[k],x=c+dc[k];if(y<0||x<0||y>=R||x>=C)continue;int j=y*C+x;if(u[j])continue;u[j]=1;d[j]=i;push(z[j]>p.z?z[j]:p.z+1e-4f,j);}}
 for(long k=m-1;k>=0;k--){int i=o[k];if(d[i]>=0)A[d[i]]+=A[i];}
 f=fopen(v[4],"wb");fwrite(d,4,T,f);fclose(f);f=fopen(v[5],"wb");fwrite(A,4,T,f);fclose(f);return 0;}
