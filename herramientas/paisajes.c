// Genera los paisajes de static/paisajes. Compilar: gcc -O3 -march=native -ffast-math -fopenmp paisajes.c -o paisajes -lm
// Uso: ./paisajes escena(0 florido,1 costa,2 valle,3 laguna,4 dunas) noche(0/1) 1080 1350 2 salida.ppm ; luego convertir a WebP.
// Paisajes de Atacama: relieve por raymarching + plantas proyectadas. uso: p escena noche ancho alto ss salida.ppm
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>
typedef struct{float x,y,z;}V;
static inline V v(float a,float b,float c){V r={a,b,c};return r;}
static inline V ad(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}static inline V mu(V a,float s){return v(a.x*s,a.y*s,a.z*s);}
static inline V ml(V a,V b){return v(a.x*b.x,a.y*b.y,a.z*b.z);}static inline float dt(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V nz(V a){return mu(a,1/sqrtf(dt(a,a)));}static inline V mx(V a,V b,float t){return ad(mu(a,1-t),mu(b,t));}
static inline float cl(float x,float a,float b){return x<a?a:x>b?b:x;}static inline float ss(float a,float b,float x){x=cl((x-a)/(b-a),0,1);return x*x*(3-2*x);}
static inline float hs(int x,int y){unsigned h=(unsigned)x*374761393u+(unsigned)y*668265263u;h=(h^(h>>13))*1274126177u;h^=h>>16;return (h&0xffffff)/16777216.f;}
static inline float no(float x,float y){float fx=floorf(x),fy=floorf(y);int i=(int)fx,j=(int)fy;x-=fx;y-=fy;float u=x*x*x*(x*(x*6-15)+10),w=y*y*y*(y*(y*6-15)+10);float a=hs(i,j),b=hs(i+1,j),c=hs(i,j+1),d=hs(i+1,j+1);return a+(b-a)*u+(c-a)*w+(a-b-c+d)*u*w;}
static float fb(float x,float y,int o){float s=0,a=.5;while(o--){s+=a*no(x,y);float t=x*1.6f+y*1.2f;y=-x*1.2f+y*1.6f;x=t+3.7f;a*=.5f;}return s;}
// crestas con cárcavas
static float rg(float x,float y,int o){float s=0,a=.5,p=1;while(o--){float n=1-fabsf(no(x,y)*2-1);n*=n;s+=a*n*p;p=cl(n*1.6f,0,1);float t=x*1.6f+y*1.2f;y=-x*1.2f+y*1.6f;x=t+7.1f;a*=.5f;}return s;}
static float CX=0,CZ=520;static int SC,NI,W,HH;static float F,HY;static V CAM,SUN;static float FOG;
static float shore(float z){return -14+z*.05f+26*sinf(z*.0075f+.6f)-z*z*.00006f;}
static float vcx(float z){return 60*sinf(z*.0016f)+z*.02f;}
static float dune(float x,float z,int o){float wx=x+60*no(x*.006f,z*.006f),wz=z+90*no(x*.005f+9,z*.004f);float h=0;
 float u=(wx*.55f+wz*.83f)/250,f=u-floorf(u),p=f<.7f?f/.7f:(1-f)/.3f;p=f<.7f?p*p*(1.6f-.6f*p):p;h+=46*p*(.30f+1.0f*no(x*.004f+3,z*.004f));
 u=(wx*.8f-wz*.6f)/75+4;f=u-floorf(u);p=f<.72f?f/.72f:(1-f)/.28f;h+=5*p*p*no(x*.011f,z*.011f);return h+3*fb(x*.01f,z*.01f,3);}
static float ter(float x,float z,int o){float r=sqrtf(x*x+z*z);
 if(SC==4){float h=dune(x,z,o);float m=ss(1800,5200,z);return h*(1-m*.7f)+m*820*rg(x*.00032f+2.2f,z*.00032f,o)*(.55f+.6f*no(x*.0002f,4));}
 if(SC==0){float h=5*fb(x*.012f,z*.012f,4)+14*ss(30,400,z)*no(x*.005f+2,z*.006f);float m=ss(420,1900,z);return h+m*(330*rg(x*.0011f+5,z*.0011f,o)+60)*(.6f+.55f*no(x*.0011f+1,2));}
 if(SC==3){float h=-2.2f+ss(74,10,z+10*no(x*.04f,z*.04f)+.05f*x)*4.2f+.5f*fb(x*.09f,z*.09f,4);
  if(z>900){float s=ss(1500,2300,z+400*no(x*.0011f,3));h+=s*(40+90*fb(x*.0014f,z*.0014f,5));
   float ox=x,oz=z;x+=1500*(fb(ox*.0007f+2,oz*.0007f,4)-.47f);z+=1500*(fb(ox*.0007f+9,oz*.0007f+4,4)-.47f);float d=hypotf(x+250,z-8600),c=cl(1-d/4300,0,1);h+=2350*powf(c,1.75f)*(1+.0f)+c*(1-c)*4*300*(rg(x*.0009f+1,z*.0009f,o)-.35f);
   d=hypotf(x-3300,z-9800);c=cl(1-d/3700,0,1);h+=1500*powf(c,1.6f)+c*(1-c)*4*260*(rg(x*.001f+8,z*.001f,o)-.35f);
   d=hypotf(x+3900,z-10500);c=cl(1-d/3600,0,1);h+=1250*powf(c,1.5f)+c*(1-c)*4*260*(rg(x*.001f+4,z*.001f,o)-.35f);}return h;}
 if(SC==1){float d=x-shore(z);float h=d<0?d*.06f:3.2f*(1-expf(-d*.028f))+.25f*fb(x*.07f,z*.07f,3)*ss(8,40,d);
  float m=ss(60,420,d)*ss(20,380,z);h+=m*(230*rg(x*.0028f+1.3f,z*.0028f,o)+35)*(.5f+.6f*no(x*.002f,z*.002f+6));
  float q=ss(900,2100,z)*ss(-420,300,d+z*.12f);h+=q*330*rg(x*.0013f+6,z*.0013f,o);
  float e=hypotf((x+560)/430,(z-3000)/520),c=cl(1-e,0,1);h+=ss(0,.75f,c)*250*(.55f+.8f*rg(x*.003f,z*.003f,o))+(c>0?6*ss(0,.1f,c):0);return h;}
 float a=fabsf(x-vcx(z)),w=330+120*no(z*.0014f,x>vcx(z)?3:8),m=ss(w,w+900,a);float h=m*(620*rg(x*.0009f+3.1f,z*.0009f,o)+230)+6*ss(w-40,w+60,a);
 h+=ss(5200,9000,z)*1100*rg(x*.00035f+4,z*.00035f,o)*1.1f;if(z<140)h+=ss(140,10,z)*(62+16*fb(x*.03f,z*.03f,5));return h;}
static float WY(){return SC==1?0:SC==3?0:-1e9f;}
static V nor(float x,float z,float e,int o){return nz(v(ter(x-e,z,o)-ter(x+e,z,o),2*e,ter(x,z-e,o)-ter(x,z+e,o)));}
static float sha(V p,V s,float t0){float r=1,t=t0;for(int i=0;i<46;i++){float y=p.y+s.y*t,h=y-ter(p.x+s.x*t,p.z+s.z*t,5);if(h<0)return 0;r=fminf(r,14*h/t);t+=cl(h*.6f,t*.04f+.05f,400);if(t>7000)break;}return ss(0,1,r);}
static V sky(V d,int est){float y=cl(d.y,0,1);float sd=cl(dt(d,SUN),0,1);
 if(!NI){V zc=v(.035f,.125f,.36f),ho=v(.50f,.66f,.80f);V c=mx(ho,zc,powf(ss(-.02f,.62f,y),.55f));c=ad(c,mu(v(1,.82f,.55f),.22f*powf(sd,6)+.5f*powf(sd,60)));
  float u=d.x/(y+.16f),w=d.z/(y+.16f);float n=fb(u*1.1f+4+SC*3,w*.42f+u*.5f,6);n=ss(.50f,.86f,n)*ss(.03f,.2f,y)*(SC==4||SC==0?.12f:.24f);return mx(c,v(.93f,.94f,.96f),n);}
 V zc=v(.0035f,.0075f,.021f),ho=v(.034f,.056f,.098f);V c=mx(ho,zc,powf(ss(-.02f,.5f,y),.6f));
 if(est){float a=d.x*.80f+(d.y-.42f)*.60f+.02f*0,b=fabsf(-d.x*.62f+(d.y-.40f)*.78f);float g=fb(d.x*7+1,d.y*7,6),n=fb(d.x*17+5,d.y*17+a,5);float m=.42f*expf(-b*b*70)*(.1f+1.5f*g*g*2);m*=1-.9f*ss(.46f,.7f,n)*expf(-b*b*260);c=ad(c,mu(v(.105f,.095f,.125f),m));}
 return c;}
typedef struct{V c;float t;}P;
static V amb(V n){V s=NI?v(.026f,.039f,.074f):v(.20f,.27f,.38f);float g=NI?.012f:.10f;return ad(mu(s,.55f+.45f*n.y),mu(v(1,.8f,.6f),g*(1-n.y*.5f)));}
static V sunc(){return NI?v(.075f,.098f,.150f):SC==4?v(2.5f,1.95f,1.35f):v(2.3f,1.95f,1.5f);}
static V fogit(V c,V d,float t){float f=1-expf(-powf(t*FOG,1.15f));V h=d;h.y=.012f;V k=sky(nz(h),0);if(!NI)k=mu(k,.92f);return mx(c,k,f);}
static float cult(float x,float z,float*fil){float q=x-vcx(z);int i=(int)floorf(q/88),j=(int)floorf((z+(i&1)*40)/130);*fil=hs(i*7+3,j*13+1);return *fil;}
static V alb(V p,V n,float t){float x=p.x,z=p.z,h=p.y;float fi=fb(x*.8f,z*.8f,4),me=fb(x*.05f,z*.05f,4);
 if(SC==4){V c=mx(v(.56f,.32f,.17f),v(.66f,.42f,.23f),me);V r=mx(v(.30f,.17f,.12f),v(.42f,.27f,.19f),fb(x*.004f,z*.004f+h*.01f,4));return mx(mu(c,.92f+.14f*fi),r,ss(2300,3600,z));}
 if(SC==0){V so=mx(v(.40f,.27f,.17f),v(.55f,.40f,.26f),me);V gr=mx(v(.13f,.19f,.06f),v(.24f,.30f,.11f),fi);float g=ss(.36f,.58f,fb(x*.02f+4,z*.02f,4));V c=mx(so,gr,g*.85f*ss(900,500,z));
  float fl=ss(.42f,.6f,fb(x*.016f+20,z*.008f+3,4))*ss(26,120,t)*ss(1300,650,z)*n.y;c=mx(c,v(.62f,.07f,.36f),fl*.72f);V r=mx(v(.33f,.21f,.15f),v(.50f,.35f,.24f),fb(x*.006f,z*.006f+h*.012f,4));return mx(c,r,ss(800,1500,z));}
 if(SC==3){V a=mx(v(.40f,.33f,.24f),v(.56f,.48f,.36f),me);a=mu(a,.75f+.5f*fi);float sal=ss(.95f,.15f,h+.7f*(fi-.5f))*ss(200,20,z);a=mx(a,v(.86f,.84f,.78f),sal*.9f);if(z>1200){V r=mx(v(.24f,.15f,.13f),v(.44f,.29f,.21f),fb(x*.0016f,z*.0016f+h*.002f,5));
   float nv=ss(1050,1500,h+900*(fb(x*.0022f,z*.0022f,5)-.5f))*ss(.5f,.78f,n.y);a=mx(r,v(.88f,.91f,.95f),nv);}return a;}
 if(SC==1){float d=x-shore(z);V a=mx(v(.58f,.48f,.34f),v(.70f,.60f,.45f),me);a=mu(a,.9f+.2f*fi);a=mx(a,v(.40f,.33f,.24f),ss(3.5f,-1,d+3*no(z*.08f,2))*.75f);V r=mx(v(.30f,.20f,.14f),v(.52f,.38f,.26f),fb(x*.012f,z*.012f+h*.03f,5));r=mx(r,v(.27f,.28f,.17f),.35f*ss(.45f,.6f,fb(x*.03f,z*.03f,3)));return mx(a,mu(r,.8f+.4f*fi),ss(3.6f,9,h+3*(me-.5f)));}
 float a=fabsf(x-vcx(z));V r=mx(v(.36f,.24f,.17f),v(.56f,.41f,.29f),fb(x*.003f,z*.003f+h*.008f,5));r=mu(r,.8f+.4f*fb(x*.05f,z*.05f,4));
 float in=ss(14,5,h)*ss(120,190,z);if(in>0){float q,k=cult(x,z,&q),u=x-vcx(z);int i=(int)floorf(u/88);float zz=z+(i&1)*40;float e=fminf(fminf(u/88-floorf(u/88),1-(u/88-floorf(u/88)))*88,fminf(zz/130-floorf(zz/130),1-(zz/130-floorf(zz/130)))*130);
   V c=k<.72f?mx(v(.075f,.125f,.035f),v(.17f,.21f,.075f),k/.72f):mx(v(.42f,.32f,.20f),v(.33f,.30f,.14f),(k-.72f)/.28f);float per=6.5f,ro=.5f+.5f*sinf((k<.4f?u:u*.6f+z*.8f)*6.283f/per);float vis=ss(1500,350,t);c=mu(c,1-vis*.62f*(k<.72f)*(1-ro)*1.0f+.12f*fi);c=mx(c,v(.50f,.40f,.28f),ss(4.5f,2.2f,e)*.8f);r=mx(r,c,in);
   float rv=fabsf(u+70+45*sinf(z*.006f)+18*sinf(z*.017f));r=mx(r,v(.10f,.20f,.07f),ss(26,14,rv)*in*.85f);r=mx(r,NI?v(.35f,.45f,.6f):v(.22f,.29f,.31f),ss(4.5f,2.6f,rv)*in);}
 return r;}
static float march(V o,V d,float tmax,int n){float t=.6f,pt=t;for(int i=0;i<n;i++){V p=ad(o,mu(d,t));float h=p.y-ter(p.x,p.z,t<400?9:t<2500?8:7);if(h<.0008f*t){float a=pt,b=t;for(int k=0;k<9;k++){float m=(a+b)/2;V q=ad(o,mu(d,m));if(q.y-ter(q.x,q.z,9)<0)b=m;else a=m;}return b;}pt=t;if(i==n-1)return t;t+=fmaxf(h*.36f,.0045f*t);if(t>tmax||(d.y>0&&p.y>3200))break;}return -1;}
static V land(V p,V d,float t){float e=fmaxf(.05f,t*.0011f);V n=nor(p.x,p.z,e,9);
 if(SC==4&&t<420){float k=ss(420,30,t)*.16f,w=(p.x*.75f+p.z*.3f+5*fb(p.x*.1f,p.z*.1f,3))*6.283f/.95f;n=nz(ad(n,mu(v(.75f,0,.3f),k*cosf(w))));}
 if(SC!=4&&t<160){float q=.03f;float a=fb(p.x*3,p.z*3,3);n=nz(ad(n,v((a-fb((p.x+q)*3,p.z*3,3))*3.2f,0,(a-fb(p.x*3,(p.z+q)*3,3))*3.2f)));}
 V a=alb(p,n,t);float di=cl(dt(n,SUN),0,1);float s=di>0?sha(ad(p,mu(n,e*1.5f)),SUN,e*2+.05f):0;V c=ml(a,ad(mu(sunc(),di*s*.62f),amb(n)));
 float bk=cl(dt(n,nz(v(-SUN.x,.15f,-SUN.z))),0,1);c=ad(c,mu(a,bk*(NI?.006f:.07f)));return c;}
static P tray(V o,V d){P r;float t=march(o,d,16000,2600);float wy=WY(),tw=d.y<0?(wy-o.y)/d.y:-1;
 if(tw>0&&(t<0||tw<t)){V p=ad(o,mu(d,tw));float dep=-ter(p.x,p.z,6);float am=SC==1?.13f:.035f;am*=ss(6000,150,tw)*.8f+.2f;float k=SC==1?.22f:.6f,q=fmaxf(.05f,tw*.002f);
  #define WV(X,Z) (fb((X)*k*.55f+(Z)*.03f,(Z)*k*1.5f,5)*1.2f)
  float a=WV(p.x,p.z);V n=nz(v((a-WV(p.x+q,p.z))*am/q*2.2f,1,(a-WV(p.x,p.z+q))*am/q*2.2f));if(tw>500)n=nz(mx(n,v(0,1,0),.4f));
  V R=ad(d,mu(n,-2*dt(d,n)));if(R.y<.01f)R.y=.01f;R=nz(R);V ref=sky(R,0);if(SC==3||tw>200){V z=ad(p,v(0,.05f,0));V R2=R;R2.y*=1.0f;float tr=march(z,R2,14000,110);if(tr>0){V h=ad(z,mu(R2,tr));ref=fogit(land(h,R2,tr),R2,tr);}}
  float fr=.03f+.97f*powf(1-cl(-dt(d,n),0,1),5);fr=cl(fr,0,SC==3?.45f:.7f);V b=SC==3?mx(v(.07f,.50f,.45f),v(.008f,.24f,.27f),ss(0,1.9f,dep)):mx(v(.07f,.30f,.31f),v(.010f,.075f,.14f),ss(0,3.4f,dep));b=mu(b,NI?.10f:1.0f);
  V c=mx(b,ref,fr);float sp=powf(cl(dt(R,SUN),0,1),NI?90:220);c=ad(c,mu(sunc(),sp*.8f));
  if(SC==1){float ds=-(p.x-shore(p.z)),ola=ds+7*fb(p.x*.03f,p.z*.02f,4)*2;float f=0;for(int i=0;i<4;i++){float c0=3+i*15+i*i*3;f=fmaxf(f,ss(2.4f+i*.7f,0,fabsf(ola-c0-6))*(1-i*.2f));}f=fmaxf(f*ss(.42f,.62f,fb(p.x*.35f,p.z*.12f,5)),.9f*ss(1.5f+1.2f*no(p.z*.5f,1),0,dep*17));f*=ss(.30f,.52f,fb(p.x*1.4f,p.z*.8f,4));c=mx(c,NI?v(.10f,.125f,.18f):v(.88f,.92f,.94f),cl(f,0,1)*ss(1600,300,tw));}
  else c=mx(c,NI?v(.08f,.1f,.13f):v(.85f,.87f,.83f),ss(.14f,0,dep)*.7f);
  r.c=fogit(c,d,tw);r.t=tw;return r;}
 if(t>0){V p=ad(o,mu(d,t));r.c=fogit(land(p,d,t),d,t);r.t=t;return r;}
 r.c=sky(d,1);r.t=1e9;return r;}
static V*B;static float*Z;
static int pj(V p,float*x,float*y,float*s){V q=ad(p,mu(CAM,-1));if(q.z<.8f)return 0;*s=F/q.z;*x=W*.5f+q.x**s;*y=HY-q.y**s;return 1;}
static void px(int x,int y,float z,V c,float a){if(x<0||y<0||x>=W||y>=HH||a<=0)return;int i=y*W+x;if(z>Z[i]*1.02f+.15f)return;B[i]=mx(B[i],c,cl(a,0,1));}
static V luz(V a,float di,V d,float t){return fogit(ml(a,ad(mu(sunc(),di*.62f),amb(v(0,.8f,0)))),d,t);}
static void blob(float x,float y,float rx,float ry,float z,V a,float t){if(rx<.35f){px(x,y,z,luz(a,.7f,v(0,0,1),t),rx*2);return;}for(int j=-ry-1;j<=ry+1;j++)for(int i=-rx-1;i<=rx+1;i++){float u=i/rx,w=j/ry,q=u*u+w*w;if(q>1)continue;V n=v(u,-w,-sqrtf(1-q));px(x+i,y+j,z,luz(a,cl(dt(n,SUN)*.7f+.35f,0,1),v(0,0,1),t),ss(1,.82f,q));}}
static void linea(float x,float y,float x2,float y2,float g,float z,V c){int n=fmaxf(fabsf(x2-x),fabsf(y2-y))+1;for(int i=0;i<=n;i++){float t=(float)i/n,X=x+(x2-x)*t,Y=y+(y2-y)*t,r=g*(1-t*.6f);if(r<.5f)px(X,Y,z,c,r*2);else for(int k=-r;k<=r;k++)px(X+k,Y,z,c,1);}}
static unsigned RS=12345;static float rn(){RS=RS*1664525u+1013904223u;return (RS>>8)/16777216.f;}
static void flor(V p,float r,V c,float ang,V cen){float x,y,s;if(!pj(p,&x,&y,&s))return;r*=s;float t=p.z-CAM.z;if(r<1.3f){px(x,y,t,luz(c,.75f,v(0,0,1),t),r*.9f);if(r>.7f)px(x+1,y,t,luz(c,.6f,v(0,0,1),t),r*.5f);return;}
 float til=.62f;for(int j=-r-1;j<=r+1;j++)for(int i=-r-1;i<=r+1;i++){float u=i/r,w=j/r/til,q=sqrtf(u*u+w*w);if(q>1)continue;float a=atan2f(w,u)+ang,pe=.62f+.38f*fabsf(cosf(a*2.5f));if(q>pe)continue;float som=.62f+.45f*(1-q)*.4f+.28f*fabsf(cosf(a*2.5f))-.12f*w+.12f*u*(SUN.x>0?1:-1);V k=q<.2f?cen:mu(c,som*1.15f);px(x+i,y+j,t,luz(k,.85f,v(0,0,1),t),ss(pe,pe-.12f,q)*1.0f);}}
static int cmp(const void*a,const void*b){float x=((V*)a)->z,y=((V*)b)->z;return x<y?1:x>y?-1:0;}
static void plantas(){
 if(SC==0){int n=0,N=340000;V*q=malloc(N*sizeof(V));for(int i=0;i<N;i++){float z=2.4f+powf(rn(),2.3f)*260,x=(rn()-.5f)*2*z*.62f;float d=fb(x*.05f+20,z*.03f+3,4),k=fb(x*.02f+4,z*.02f,4);if(rn()>ss(.38f,.62f,d)*.8f+.04f)continue;q[n++]=v(x,k,z);}qsort(q,n,sizeof(V),cmp);
  for(int i=0;i<n;i++){float x=q[i].x,z=q[i].z,g=ter(x,z,9),x1,y1,s,x2,y2;float al=.10f+.16f*rn();if(!pj(v(x,g,z),&x1,&y1,&s))continue;float l=(rn()-.5f)*.08f;pj(v(x+l,g+al,z),&x2,&y2,&s);V ve=mx(v(.10f,.17f,.04f),v(.24f,.32f,.10f),rn());V lc=luz(ve,.5f,v(0,0,1),z);
   if(z<60){linea(x1,y1,x2,y2,cl(s*.004f,.3f,3),z,lc);if(z<22)for(int k=0;k<3;k++){float a=(rn()-.5f)*.16f;linea(x1,y1,x1+a*s,y1-(.03f+.05f*rn())*s,cl(s*.007f,.4f,5),z,luz(mu(ve,.7f+.6f*rn()),.5f,v(0,0,1),z));}}
   float w=.62f*fb(x*.09f+40,z*.05f,3)/.875f+.18f*rn()+.10f;V c=w<.61f?mx(v(.60f,.035f,.34f),v(.78f,.12f,.50f),rn()):w<.67f?mx(v(.46f,.36f,.78f),v(.62f,.52f,.86f),rn()):w<.70f?v(.90f,.88f,.84f):v(.92f,.68f,.07f);if(rn()<.04f)c=v(.80f,.12f,.06f);flor(v(x+l,g+al,z),.024f+.018f*rn(),c,rn()*6,w<.67f?v(.95f,.85f,.55f):v(.75f,.45f,.05f));}free(q);}
 if(SC==1){V q[170];int n=0;for(int i=0;i<115;i++){float z=9+powf(rn(),1.7f)*95,x=17+(rn()-.38f)*z*.9f;if(x-shore(z)<9)continue;q[n++]=v(x,0,z);}qsort(q,n,sizeof(V),cmp);
  for(int i=0;i<n;i++){int m=4+rn()*9;for(int k=0;k<m;k++){float a=rn()*6.28f,r=rn()*.75f,x=q[i].x+cosf(a)*r,z=q[i].z+.6f-k*1.1f/m,g=ter(x,z,9),R=.13f+.14f*rn(),x1,y1,s;if(!pj(v(x,g+R*1.05f,z),&x1,&y1,&s))continue;R*=s;float t=z-CAM.z,Ry=R*1.25f;
    for(int j=-R*.45f;j<R*.45f;j++)for(int u=-R*1.7f;u<R*1.7f;u++){float e=(u*u)/(R*R*2.7f)+(j*j)/(R*R*.19f);px(x1+u-R*.45f,y1+Ry*.88f+j,t-.4f,luz(v(.35f,.28f,.2f),0,v(0,0,1),t),.62f*ss(1,.35f,e));}
    if(R<2){blob(x1,y1,R,Ry,t,v(.30f,.36f,.28f),t);continue;}int cs=11+rn()*4;float fa=rn()*3;for(int j=-Ry;j<=Ry;j++)for(int u=-R;u<=R;u++){float X=u/R,Y=j/Ry,e=X*X+Y*Y;if(e>1)continue;float zz=sqrtf(1-e),lon=atan2f(X,zz);float ri=.5f+.5f*cosf(lon*cs+fa);V nn=nz(v(X+.35f*sinf(lon*cs+fa),-Y,-zz));V al=mx(v(.13f,.18f,.13f),v(.42f,.48f,.38f),ri);al=mx(al,v(.62f,.58f,.45f),ss(-.72f,-.98f,Y)*.8f);if(ri>.93f&&((int)(Y*Ry/fmaxf(R*.16f,2))&1))al=v(.16f,.12f,.09f);px(x1+u,y1+j,t,luz(al,cl(dt(nn,SUN)*.85f+.15f,0,1),v(0,0,1),t),ss(1,.93f,e));}
    if(rn()<.45f)for(int f=0;f<2;f++)flor(v(x+(rn()-.5f)*.1f,g+R/s*2.2f,z-.05f),.05f,v(.92f,.74f,.10f),rn()*6,v(.8f,.5f,.05f));}}}
 if(SC==3){int n=0;V*q=malloc(2600*sizeof(V));for(int i=0;i<2600;i++){float z=3.2f+powf(rn(),1.5f)*56,x=(rn()-.5f)*z*1.3f;if(ter(x,z,6)<.75f||fb(x*.13f+2,z*.13f,3)<.47f)continue;q[n++]=v(x,0,z);}qsort(q,n,sizeof(V),cmp);
  for(int i=0;i<n;i++){float x=q[i].x,z=q[i].z,g=ter(x,z,9),A=.22f+.22f*rn();int m=z<14?150:z<30?70:34;for(int k=0;k<m;k++){float a=rn()*6.28f,r=rn(),x1,y1,s,x2,y2,xm,ym;pj(v(x+cosf(a)*r*.09f,g-.02f,z+sinf(a)*r*.09f),&x1,&y1,&s);float o=(.25f+.75f*r)*A*.9f,hh=A*(1.05f-.55f*r*r);pj(v(x+cosf(a)*o*.45f,g+hh*.75f,z+sinf(a)*o*.45f),&xm,&ym,&s);pj(v(x+cosf(a)*o,g+hh,z+sinf(a)*o),&x2,&y2,&s);V c=mx(v(.42f,.31f,.11f),v(.84f,.70f,.36f),rn());c=mu(c,.55f+.6f*(cosf(a)*SUN.x>0?1:.45f));V l=luz(c,.75f,v(0,0,1),z);float gr=cl(s*.0035f,.28f,2.6f);linea(x1,y1,xm,ym,gr,z,mu(l,.72f));linea(xm,ym,x2,y2,gr*.6f,z,l);}}free(q);}
 if(SC==2){int n=0;V*q=malloc(9000*sizeof(V));for(int i=0;i<9000;i++){float z=210+powf(rn(),1.4f)*2600,x=vcx(z)+(rn()-.5f)*700,u=x-vcx(z);if(ter(x,z,5)>9)continue;float rv=fabsf(u+70+45*sinf(z*.006f)+18*sinf(z*.017f));float e=u/88-floorf(u/88);if(!(rv>9&&rv<26)&&!(e<.03f&&rn()<.8f)&&rn()>.05f)continue;q[n++]=v(x,0,z);}qsort(q,n,sizeof(V),cmp);
  for(int i=0;i<n;i++){float x1,y1,s,R=2.2f+2.6f*rn(),z=q[i].z,x=q[i].x;pj(v(x,R*1.1f,z),&x1,&y1,&s);V c=mx(v(.045f,.085f,.025f),v(.12f,.17f,.05f),rn());for(int k=0;k<6;k++)blob(x1+(rn()-.5f)*R*s*1.2f,y1+(rn()-.5f)*R*s*1.1f,R*s*.55f,R*s*.55f,z-3,mu(c,.8f+.5f*rn()),z);}
  // Copiapó al fondo: casas de día, luces de noche
  for(int i=0;i<(NI?1500:3400);i++){float z=1500+rn()*2700,x=vcx(z)+(rn()-.5f)*(300+z*.22f),g=ter(x,z,6),x1,y1,s;if(g>90||no(x*.006f,z*.004f)<.34f)continue;float al=2.5f+2.5f*rn();if(rn()<.015f)al=9+9*rn();pj(v(x,g+al,z),&x1,&y1,&s);float a=(5+7*rn())*s*.5f,b=al*s;if(!NI){V c=mx(v(.30f,.22f,.16f),v(.52f,.46f,.38f),rn());V l=luz(c,.75f,v(0,0,1),z);for(int j=0;j<=b;j++)for(int k=-a;k<=a;k++)px(x1+k,y1+j,z-30,k>a*.3f?mu(l,.6f):l,.95f);}
   else if(rn()<.62f){V c=rn()<.78f?v(1,.60f,.22f):v(.85f,.90f,1);float br=.12f+.8f*rn()*rn()*rn(),R=W/1080.f*2.6f;for(int j=-6;j<=6;j++)for(int k=-6;k<=6;k++){int X=x1+k,Y=y1+j;if(X<0||Y<0||X>=W||Y>=HH||z>Z[Y*W+X]+60)continue;float d=(j*j+k*k)/(R*R);B[Y*W+X]=ad(B[Y*W+X],mu(c,br*(expf(-d*2.4f)+.05f*expf(-d*.25f))));}}}free(q);}}
static float aces(float x){x=fmaxf(x,0);return cl(x*(2.51f*x+.03f)/(x*(2.43f*x+.59f)+.14f),0,1);}
int main(int c,char**a){SC=atoi(a[1]);NI=atoi(a[2]);int w=atoi(a[3]),h=atoi(a[4]),S=atoi(a[5]);if(c>8){CX=atof(a[7]);CZ=atof(a[8]);}W=w*S;HH=h*S;F=W*1.08f;float hor[]={.665f,.63f,.60f,.665f,.625f};HY=HH*hor[SC];
 float cy[]={1.55f,3.4f,0,3.6f,9};CAM=v(0,0,0);if(SC==1)CAM.x=17;if(SC==4)CAM=v(CX,0,CZ);if(SC==2)CAM.z=60;CAM.y=ter(CAM.x,CAM.z,9)+(SC==2?46:cy[SC]);
 V su[]={{-.62f,.44f,.35f},{.55f,.50f,-.35f},{-.70f,.42f,.10f},{-.72f,.46f,-.30f},{-.86f,.24f,.22f}};SUN=nz(su[SC]);float fg[]={.00016f,.00011f,.000085f,.000030f,.000095f};FOG=fg[SC];
 B=malloc(sizeof(V)*W*HH);Z=malloc(4*W*HH);
 #pragma omp parallel for schedule(dynamic,8)
 for(int y=0;y<HH;y++)for(int x=0;x<W;x++){P p=tray(CAM,nz(v((x+.5f-W*.5f)/F,(HY-y-.5f)/F,1)));B[y*W+x]=p.c;V d=nz(v((x+.5f-W*.5f)/F,(HY-y-.5f)/F,1));Z[y*W+x]=p.t*d.z;}
 if(NI){RS=99;int n=1500;for(int i=0;i<n;i++){int x=rn()*W,y=rn()*HY;float m=powf(rn(),7)*1.5f+.05f;V k=mx(v(.75f,.85f,1),v(1,.86f,.68f),rn()*rn());float R=(.55f+m*.6f)*W/1080.f;float al=ss(0,.12f,(HY-y)/F);int L=R*4+1;for(int j=-L;j<=L;j++)for(int i2=-L;i2<=L;i2++){int X=x+i2,Y=y+j;if(X<0||Y<0||X>=W||Y>=HH||Z[Y*W+X]<1e8)continue;B[Y*W+X]=ad(B[Y*W+X],mu(k,(m*.7f+.05f)*al*expf(-(i2*i2+j*j)/(R*R))));}}}
 RS=4321;plantas();
 float ex=NI?2.2f:(SC==1?.66f:SC==3?.70f:.78f);FILE*f=fopen(a[6],"wb");fprintf(f,"P6\n%d %d\n255\n",w,h);unsigned char*o=malloc(3*w);for(int y=0;y<h;y++){for(int x=0;x<w;x++){V s=v(0,0,0);for(int j=0;j<S;j++)for(int i=0;i<S;i++){V q=B[(y*S+j)*W+x*S+i];if(NI){float l=.25f*q.x+.6f*q.y+.15f*q.z;q=mx(q,v(l*.80f,l*.98f,l*1.32f),.42f*ss(.30f,.12f,l));}s=ad(s,v(aces(q.x*ex),aces(q.y*ex),aces(q.z*ex)));}s=mu(s,1.f/(S*S));float di=(hs(x,y)-.5f)/255;o[x*3]=cl(powf(s.x,.4545f)+di,0,1)*255;o[x*3+1]=cl(powf(s.y,.4545f)+di,0,1)*255;o[x*3+2]=cl(powf(s.z,.4545f)+di,0,1)*255;}fwrite(o,3,w,f);}fclose(f);return 0;}
