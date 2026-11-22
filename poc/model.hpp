// Specialized inference for the existing equivariant networks, with identical
// learned weights, features, attention, heads and policy normalization.
// macOS: Accelerate; Linux: any CBLAS implementation (e.g. OpenBLAS).
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <string>
#include <unordered_map>

struct Matrix {
    int rows,cols;
    std::vector<float> x;
    Matrix(int r,int c):rows(r),cols(c),x(size_t(r)*c) {}
    float *row(int r) {return x.data()+size_t(r)*cols;}
    const float *row(int r) const {return x.data()+size_t(r)*cols;}
};
struct Parameter {
    std::vector<float> x;
    std::vector<ssize_t> shape;
};

class Model {
    int width,global_width,heads;
    bool rich,board_refine,group_policy;
    std::unordered_map<std::string,Parameter> params;
    const Parameter &param(const std::string &name) const {return params.at(name);}
    Matrix linear(const Matrix &input,const std::string &name,bool bias=true) const {
        const auto &w=param(name+".weight");
        if(w.shape.size()!=2 || w.shape[1]!=input.cols) throw std::runtime_error("weight shape: "+name);
        int out=int(w.shape[0]);Matrix result(input.rows,out);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,input.rows,out,input.cols,
            1.f,input.x.data(),input.cols,w.x.data(),input.cols,0.f,result.x.data(),out);
        if(bias) {
            const auto &b=param(name+".bias").x;
            for(int r=0;r<input.rows;++r) for(int c=0;c<out;++c) result.row(r)[c]+=b[c];
        }
        return result;
    }
    Matrix norm(const Matrix &input,const std::string &name) const {
        const auto &w=param(name+".weight").x,&b=param(name+".bias").x;
        Matrix result(input.rows,input.cols);
        for(int r=0;r<input.rows;++r) {
            const float *x=input.row(r);float *y=result.row(r);
            double sum=0.,square=0.;for(int c=0;c<input.cols;++c) sum+=x[c];
            float mean=float(sum/input.cols);
            for(int c=0;c<input.cols;++c) {double d=double(x[c])-mean;square+=d*d;}
            float scale=1.f/std::sqrt(float(square/input.cols)+1e-5f);
            for(int c=0;c<input.cols;++c) y[c]=(x[c]-mean)*scale*w[c]+b[c];
        }
        return result;
    }
    static void relu(Matrix &a) {for(float &x:a.x) x=std::max(x,0.f);}
    static void residual(Matrix &a,const Matrix &b) {for(size_t i=0;i<a.x.size();++i) a.x[i]+=b.x[i];}
    Matrix attention(const Matrix &input,int length,const std::string &name) const {
        auto normalized=norm(input,name+".norm1");
        const auto &w=param(name+".self_attn.in_proj_weight");
        const auto &bias=param(name+".self_attn.in_proj_bias").x;
        Matrix qkv(input.rows,3*width);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,input.rows,3*width,width,
                    1.f,normalized.x.data(),width,w.x.data(),width,0.f,qkv.x.data(),3*width);
        for(int r=0;r<input.rows;++r) for(int c=0;c<3*width;++c) qkv.row(r)[c]+=bias[c];
        Matrix attended(input.rows,width);
        int d=width/heads;float scale=1.f/std::sqrt(float(d));
        for(int base=0;base<input.rows;base+=length) for(int h=0;h<heads;++h) {
            for(int i=0;i<length;++i) {
                const float *q=qkv.row(base+i)+h*d;
                float scores[5],best=-std::numeric_limits<float>::infinity(),total=0;
                for(int j=0;j<length;++j) {
                    const float *k=qkv.row(base+j)+width+h*d;float dot=0;
                    for(int c=0;c<d;++c) dot+=(q[c]*scale)*k[c];
                    scores[j]=dot;best=std::max(best,dot);
                }
                for(int j=0;j<length;++j) {scores[j]=std::exp(scores[j]-best);total+=scores[j];}
                for(int j=0;j<length;++j) scores[j]/=total;
                float *out=attended.row(base+i)+h*d;
                for(int j=0;j<length;++j) {
                    const float *v=qkv.row(base+j)+2*width+h*d;
                    for(int c=0;c<d;++c) out[c]+=scores[j]*v[c];
                }
            }
        }
        auto projected=linear(attended,name+".self_attn.out_proj");residual(projected,input);
        if(rich) {
            auto hidden=linear(norm(projected,name+".norm2"),name+".mlp.0");relu(hidden);
            auto output=linear(hidden,name+".mlp.3");residual(projected,output);
        }
        return projected;
    }
public:
    Model(py::dict weights,int e,int g,int h,bool r,bool b,bool groups):
        width(e),global_width(g),heads(h),rich(r),board_refine(b),group_policy(groups) {
        if(width<1 || heads<1 || width%heads || global_width<1) throw std::invalid_argument("invalid model dimensions");
        for(auto item:weights) {
            auto a=py::cast<py::array_t<float,py::array::c_style>>(item.second);
            Parameter p;p.x.assign(a.data(),a.data()+a.size());
            for(int i=0;i<a.ndim();++i) p.shape.push_back(a.shape(i));
            params.emplace(py::cast<std::string>(item.first),std::move(p));
        }
    }
    py::tuple evaluate(py::array_t<float,py::array::c_style> spatial,
                       py::array_t<float,py::array::c_style> nonspatial,
                       py::array_t<float,py::array::c_style> mask) const {
        int batch=int(spatial.shape(0));
        if(spatial.size()!=batch*408 || nonspatial.size()!=batch*69 || mask.size()!=batch*28)
            throw std::invalid_argument("expected two-player observation shapes");
        Matrix ns(batch,69);std::copy(nonspatial.data(),nonspatial.data()+nonspatial.size(),ns.x.begin());
        auto nse=linear(ns,"non_spatial_embedder",false);
        Matrix tokens(batch*8*5,width);
        const auto &card=param("card_embedder.weight").x,&cls=param("column_summary_token").x;
        for(int b=0;b<batch;++b) for(int p=0;p<2;++p) for(int c=0;c<4;++c) {
            int base=((b*2+p)*4+c)*5;
            std::copy(cls.begin(),cls.end(),tokens.row(base));
            std::copy(nse.row(b),nse.row(b)+width,tokens.row(base+1));
            for(int r=0;r<3;++r) {
                const float *onehot=spatial.data()+((b*2+p)*12+r*4+c)*17;
                int index=int(std::max_element(onehot,onehot+17)-onehot);
                for(int e=0;e<width;++e) tokens.row(base+2+r)[e]=card[e*17+index];
            }
        }
        for(int block=0;block<3;++block) tokens=attention(tokens,5,"card_within_column_attention."+std::to_string(block));
        Matrix columns(batch*8,width);
        for(int i=0;i<batch*8;++i) std::copy(tokens.row(i*5),tokens.row(i*5)+width,columns.row(i));
        columns=attention(columns,4,"column_within_board_attention");
        if(board_refine) {
            auto hidden=linear(norm(columns,"board_refinement.mlp.0"),"board_refinement.mlp.1");relu(hidden);
            auto out=linear(hidden,"board_refinement.mlp.3");residual(columns,out);
        }
        Matrix global_in(batch,3*width);
        for(int b=0;b<batch;++b) {
            for(int p=0;p<2;++p) for(int c=0;c<4;++c) for(int e=0;e<width;++e)
                global_in.row(b)[p*width+e]+=columns.row(b*8+p*4+c)[e];
            std::copy(nse.row(b),nse.row(b)+width,global_in.row(b)+2*width);
        }
        auto global=linear(global_in,"global_state_embedder.0");relu(global);
        global=linear(global,"global_state_embedder.2");
        auto value_logits=linear(global,"value_tail.mlp.0");
        auto nonpos=linear(global,"policy_tail.non_positional_logits_mlp.0");
        Matrix pos_in(batch*12,2*width+global_width);
        for(int b=0;b<batch;++b) for(int r=0;r<3;++r) for(int c=0;c<4;++c) {
            float *out=pos_in.row(b*12+r*4+c);
            std::copy(tokens.row((b*8+c)*5+2+r),tokens.row((b*8+c)*5+2+r)+width,out);
            std::copy(columns.row(b*8+c),columns.row(b*8+c)+width,out+width);
            std::copy(global.row(b),global.row(b)+global_width,out+2*width);
        }
        auto pos=linear(pos_in,"policy_tail.positional_logits_mlp.0");relu(pos);
        pos=linear(pos,"policy_tail.positional_logits_mlp.2");
        if(rich) {relu(pos);pos=linear(pos,"policy_tail.positional_logits_mlp.4");}
        py::array_t<float> values({batch,2}),policies({batch,28});
        for(int b=0;b<batch;++b) {
            float maximum=std::max(value_logits.row(b)[0],value_logits.row(b)[1]);
            float v0=std::exp(value_logits.row(b)[0]-maximum),v1=std::exp(value_logits.row(b)[1]-maximum);
            values.mutable_data()[b*2]=v0/(v0+v1);values.mutable_data()[b*2+1]=v1/(v0+v1);
            State s;const float *sp=spatial.data()+b*408;
            for(int i=0;i<24;++i) s.board[i]=int(std::max_element(sp+i*17,sp+(i+1)*17)-(sp+i*17));
            for(int i=0;i<50;++i) s.game[i]=int16_t(nonspatial.data()[b*69+i]);
            Groups groups(s,group_policy);
            float logits[28],pooled[28]{},weights[28]{},best=-std::numeric_limits<float>::infinity(),total=0;
            for(int a=0;a<4;++a) logits[a]=nonpos.row(b)[a];
            for(int i=0;i<12;++i) {logits[4+i]=pos.row(b*12+i)[0];logits[16+i]=pos.row(b*12+i)[1];}
            for(int a=0;a<A;++a) if(groups.group[a]>=0) pooled[groups.group[a]]+=logits[a];
            for(int g=0;g<groups.count;++g) {pooled[g]/=groups.size[g];best=std::max(best,pooled[g]);}
            for(int g=0;g<groups.count;++g) {weights[g]=std::exp(pooled[g]-best);total+=weights[g];}
            for(int a=0;a<A;++a) {
                int g=groups.group[a];policies.mutable_data()[b*28+a]=g<0?0.f:weights[g]/total/groups.size[g];
            }
        }
        return py::make_tuple(values,policies);
    }
};
