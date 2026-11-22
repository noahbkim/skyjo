// Experimental two-player Skyjo engine and resumable sampled-chance PUCT.
// No fast-math: tree decisions depend on small floating-point differences.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
constexpr int A = 28, PACK = 92, SPATIAL = 408, NONSPATIAL = 69;
constexpr int COUNTS[15] = {5,10,15,10,10,10,10,10,10,10,10,10,10,10,10};

// NumPy's public bitgen_t ABI; the Python Generator owns this storage.
struct BitGen {
    void *state;
    uint64_t (*next_uint64)(void *);
    uint32_t (*next_uint32)(void *);
    double (*next_double)(void *);
    uint64_t (*next_raw)(void *);
};
struct Random {
    py::object owner;
    BitGen *bitgen;
    explicit Random(py::object rng) : owner(std::move(rng)) {
        auto capsule = owner.attr("bit_generator").attr("capsule");
        bitgen = static_cast<BitGen *>(PyCapsule_GetPointer(capsule.ptr(), "BitGenerator"));
        if (!bitgen) throw py::error_already_set();
    }
    double uniform() { return bitgen->next_double(bitgen->state); }
    int integer(uint32_t n) {
        if (n == 1) return 0;
        uint64_t m = uint64_t(bitgen->next_uint32(bitgen->state)) * n;
        uint32_t low = uint32_t(m);
        if (low < n) {
            uint32_t threshold = uint32_t(-n) % n;
            while (low < threshold) {
                m = uint64_t(bitgen->next_uint32(bitgen->state)) * n;
                low = uint32_t(m);
            }
        }
        return int(m >> 32);
    }
};

struct State {
    std::array<int16_t,50> game{};
    std::array<int16_t,24> board{};
    std::array<int16_t,15> deck{};
    int turn=0, countdown=-1, pending=-1;
    int player() const { return turn % 2; }
    int top() const {
        for(int c=0;c<15;++c) if(game[c]) return c;
        throw std::runtime_error("missing top card");
    }
    int phase() const {
        for(int i=0;i<4;++i) if(game[30+i]) return i;
        throw std::runtime_error("missing phase");
    }
    void phase(int p) { for(int i=0;i<4;++i) game[30+i]=(i==p); }
    int hidden(int p=-1) const {
        return int(std::count(board.begin()+(p<0?0:12*p),
                              board.begin()+(p<0?24:12*(p+1)),15));
    }
    int slack() const { return std::accumulate(deck.begin(),deck.end(),0)-hidden(); }
    int swap_top(int card) { int old=top(); game[old]=0;game[card]=1;return old; }
    void push_top(int card) { ++game[15+swap_top(card)]; }
    void rotate() {
        std::swap(game[34],game[35]); std::swap(game[42],game[43]);
        for(int i=0;i<12;++i) std::swap(board[i],board[i+12]);
    }
    void clear(int col) {
        int card=board[col];
        if(card<15 && board[col+4]==card && board[col+8]==card) {
            board[col]=board[col+4]=board[col+8]=16;
            for(int j=0;j<3;++j) push_top(card);
        }
    }
    int sample(Random &rng) {
        int total=std::accumulate(deck.begin(),deck.end(),0);
        if(!total) {
            for(int c=0;c<15;++c) { deck[c]=game[15+c]; game[15+c]=0; total+=deck[c]; }
            if(!total) throw std::runtime_error("empty deck and discards");
        }
        if(pending>=0) { int c=pending; pending=-1; return c; }
        int pick=int(rng.uniform()*total);
        for(int c=0;c<15;++c) { if(pick<deck[c]) return c;pick-=deck[c]; }
        throw std::runtime_error("invalid card sample");
    }
    void reveal(int slot,Random &rng) {
        if(board[slot]!=15) throw std::runtime_error("reveal visible slot");
        int c=sample(rng);board[slot]=c;--deck[c];clear(slot%4);
    }
    void finish_turn(int last) {
        rotate();
        if(countdown<0 && (hidden(1)==0 || (turn-last)/2>20)) countdown=2;
        else if(countdown>=0) --countdown;
        ++turn;
    }
    std::array<int,2> raw_scores() const {
        std::array<int,2> result{};
        for(int i=0;i<24;++i) if(board[i]<15) result[i/12]+=board[i]-2;
        return result;
    }
    std::array<int,2> round_scores() const {
        auto r=raw_scores();
        // Ending player (current seat zero) is charged first, exactly as reference.
        if(r[0]>=r[1] || (turn-game[42])/2>20) r[0]*=2;
        if((turn-game[43])/2>20) r[1]*=2;
        return r;
    }
    std::array<int,2> totals() const {
        auto r=countdown==0?round_scores():std::array<int,2>{};
        r[0]+=game[34];r[1]+=game[35];return r;
    }
    bool game_over() const { auto r=totals();return countdown==0 && (r[0]>=100 || r[1]>=100); }
    std::array<float,2> terminal_value() const {
        auto t=totals();float v=t[0]==t[1]?.5f:float(t[0]<t[1]);
        return player()==0?std::array<float,2>{v,1-v}:std::array<float,2>{1-v,v};
    }
    std::array<int,28> legal() const {
        std::array<int,28> out{};
        if(countdown==0) return out;
        int p=phase();
        if(p==0) out[0]=out[1]=1;
        else if(p==1) out[2]=out[3]=1;
        else for(int i=0;i<12;++i) {
            if(p==2 && board[i]==15) out[4+i]=1;
            if(board[i]!=16) out[16+i]=1;
        }
        return out;
    }
    bool random_action(int a) const { return a<3 || (a>=4 && a<16) || (a>=16 && board[a-16]==15); }
    State apply(int a,Random &rng) const {
        State s=*this;
        if(countdown==0 || a<0 || a>=28 || !legal()[a]) throw std::runtime_error("illegal action");
        if(a<2) {
            s.reveal(a==0?4:1,rng);s.game[42]=s.turn;s.finish_turn(s.turn);
            if(std::count_if(s.board.begin(),s.board.end(),[](int c){return c<15;})==4) {
                s.phase(1);s.pending=-1;s.countdown=-1;
            }
        } else if(a==2) {
            int c=s.sample(rng);s.push_top(c);--s.deck[c];s.phase(2);
            if(s.countdown>=0) --s.countdown;
        } else if(a==3) { s.phase(3);if(s.countdown>=0) --s.countdown; }
        else if(a<16) {
            s.reveal(a-4,rng);s.game[42]=s.turn;s.phase(1);s.finish_turn(s.turn);
        } else {
            int slot=a-16,old=s.board[slot],last=s.game[42];
            if(old==15) {old=s.sample(rng);--s.deck[old];last=s.turn;s.game[42]=s.turn;}
            s.board[slot]=s.swap_top(old);s.clear(slot%4);s.phase(1);s.finish_turn(last);
        }
        if(s.countdown==0) for(int p=0;p<2;++p) {
            for(int slot=0;slot<12;++slot) if(s.board[slot]==15) s.reveal(slot,rng);
            s.rotate();
        }
        return s;
    }
    static State fresh(Random &rng,int starting=0,std::array<int,2> scores={0,0}) {
        State s;s.board.fill(15);std::copy(COUNTS,COUNTS+15,s.deck.begin());
        s.phase(0);int card=s.sample(rng);s.game[card]=1;--s.deck[card];
        s.turn=starting;s.game[34]=scores[0];s.game[35]=scores[1];
        s.game[42]=s.game[43]=starting;
        for(int p=0;p<2;++p) {s.reveal(0,rng);s.rotate();}
        return s;
    }
    State next_round(Random &rng) const {
        if(countdown!=0 || game_over()) throw std::runtime_error("invalid next round");
        return fresh(rng,player(),totals());
    }
    static State unpack(const int16_t *p) {
        State s;std::copy(p,p+50,s.game.begin());std::copy(p+50,p+74,s.board.begin());
        std::copy(p+74,p+89,s.deck.begin());s.turn=p[89];s.countdown=p[90];s.pending=p[91];return s;
    }
    void pack(int16_t *p) const {
        std::copy(game.begin(),game.end(),p);std::copy(board.begin(),board.end(),p+50);
        std::copy(deck.begin(),deck.end(),p+74);p[89]=turn;p[90]=countdown;p[91]=pending;
    }
    void encode(float *spatial,float *nonspatial,float *mask) const {
        std::fill(spatial,spatial+SPATIAL,0.f);
        for(int i=0;i<24;++i) spatial[i*17+board[i]]=1;
        for(int i=0;i<50;++i) nonspatial[i]=game[i];
        for(int i=0;i<15;++i) nonspatial[50+i]=deck[i];
        nonspatial[65]=turn;nonspatial[66]=countdown;
        nonspatial[67]=turn-game[42];nonspatial[68]=turn-game[43];
        auto actions=legal();for(int i=0;i<A;++i) mask[i]=actions[i];
    }
};

struct Groups {
    int count=0;
    std::array<int,A> rep{}, group{}, size{};
    explicit Groups(const State &s,bool merge) {
        group.fill(-1);auto mask=s.legal();std::array<std::array<int,3>,4> columns;
        for(int c=0;c<4;++c) { columns[c]={s.board[c],s.board[c+4],s.board[c+8]};std::sort(columns[c].begin(),columns[c].end()); }
        for(int a=0;a<A;++a) if(mask[a]) {
            int found=-1;
            if(merge && a>=4) for(int g=0;g<count;++g) {
                int b=rep[g];if(b<4 || (a<16)!=(b<16)) continue;
                int i=a-(a<16?4:16),j=b-(b<16?4:16);
                if(s.board[i]==s.board[j] && columns[i%4]==columns[j%4]) {found=g;break;}
            }
            if(found<0) {found=count;rep[count++]=a;}
            group[a]=found;++size[found];
        }
    }
};

py::array_t<int16_t> packed(const State &s) {py::array_t<int16_t> out(PACK);s.pack(out.mutable_data());return out;}
State checked_state(py::array_t<int16_t,py::array::c_style> p) {
    if(p.size()!=PACK) throw std::invalid_argument("expected 92 packed state entries");
    return State::unpack(p.data());
}

struct Config {
    double cpuct=1.,fpu=0.,epsilon=.25,alpha=0.;
    bool merge=true,group_noise=false,uniform=false;
    explicit Config(py::dict d) {
        cpuct=py::cast<double>(d["c_puct"]);fpu=py::cast<double>(d["fpu_reduction"]);
        epsilon=py::cast<double>(d["dirichlet_epsilon"]);
        alpha=d["dirichlet_alpha"].is_none()?0.:py::cast<double>(d["dirichlet_alpha"]);
        merge=py::cast<bool>(d["merge_symmetric_actions"]);
        group_noise=py::cast<bool>(d["group_root_noise"]);
        uniform=py::cast<bool>(d["uniform_group_priors"]);
    }
};

enum Kind { DECISION, CHANCE, BOUNDARY };
struct Node {
    Kind kind;
    State state;
    int action=-1,visits=0,samples=0;
    bool expanded=false,cached=false;
    std::array<double,2> value{},model{};
    std::array<float,2> sample_total{};
    Groups groups;
    std::array<double,A> priors{};
    std::array<int,A> children;
    std::array<int,15> outcome_child,weights{};
    std::vector<int> outcome_order;
    int weight_total=0;
    State completed;
    Node(Kind k,const State &s,int a,bool merge):kind(k),state(s),action(a),groups(s,merge) {
        children.fill(-1);outcome_child.fill(-1);
    }
};
struct RecyclingRisk {};

class Tree {
public:
    Random rng;
    Config config;
    State root_state,request_state;
    int budget,completed=0,pending=-1,restarts=0;
    bool merge;
    py::object saved_rng;
    std::deque<Node> nodes;
    std::vector<int> path;
    Tree(State state,py::object random,const Config &c,int iterations):
        rng(random),config(c),root_state(state),budget(iterations),merge(c.merge && state.slack()>=1) {
        saved_rng=py::module_::import("copy").attr("deepcopy")(rng.owner.attr("bit_generator").attr("state"));
        nodes.emplace_back(DECISION,state,-1,merge);
    }
    int create(Kind kind,const State &s,int action) {
        int id=int(nodes.size());nodes.emplace_back(kind,s,action,merge);return id;
    }
    void expand(int id,const float *value,const float *policy) {
        Node &n=nodes[id];
        if(merge && n.state.slack()<1) throw RecyclingRisk{};
        n.expanded=true;
        for(int p=0;p<2;++p) n.value[p]=n.model[p]=value[(p-n.state.player()+2)%2];
        for(int a=0;a<A;++a) if(n.groups.group[a]>=0) n.priors[n.groups.group[a]]+=policy[a];
        if(config.uniform) for(int g=0;g<n.groups.count;++g) n.priors[g]=1./n.groups.count;
        if(id==0 && config.epsilon) {
            Groups noise_groups(n.state,config.group_noise?merge:false);
            py::array_t<double> alphas(noise_groups.count);
            std::fill(alphas.mutable_data(),alphas.mutable_data()+noise_groups.count,
                      config.alpha?config.alpha:10./noise_groups.count);
            auto noise=py::cast<py::array_t<double>>(rng.owner.attr("dirichlet")(alphas));
            std::array<double,A> aggregated{};
            for(int a=0;a<A;++a) if(n.groups.group[a]>=0) {
                int ng=noise_groups.group[a];
                float distributed=float(noise.data()[ng]/noise_groups.size[ng]);
                aggregated[n.groups.group[a]]+=distributed;
            }
            for(int g=0;g<n.groups.count;++g)
                n.priors[g]=(1-config.epsilon)*n.priors[g]+config.epsilon*aggregated[g];
        }
    }
    int select(Node &n) {
        double best=-std::numeric_limits<double>::infinity();std::array<double,A> scores{};
        double scale=config.cpuct*std::sqrt(n.visits+1.);
        for(int g=0;g<n.groups.count;++g) {
            int id=n.children[g];
            double q=id<0?n.value[n.state.player()]-config.fpu:nodes[id].value[n.state.player()];
            int visits=id<0?0:nodes[id].visits;
            scores[g]=q+scale*n.priors[g]/(visits+1.);best=std::max(best,scores[g]);
        }
        std::array<int,A> ties{};int count=0;
        for(int g=0;g<n.groups.count;++g) if(std::abs(scores[g]-best)<1e-5) ties[count++]=g;
        if(count==0) throw std::runtime_error("nonfinite PUCT scores");
        int g=ties[count==1?0:rng.integer(count)];
        if(n.children[g]<0) {
            int a=n.groups.rep[g];
            if(n.state.countdown==1) n.children[g]=create(BOUNDARY,n.state,a);
            else if(n.state.random_action(a)) n.children[g]=create(CHANCE,n.state,a);
            else n.children[g]=create(DECISION,n.state.apply(a,rng),a);
        }
        return n.children[g];
    }
    int outcome(Node &n) {
        State prepared=n.state;
        // Ordinary chance actions consume exactly one card. Its identity is a
        // collision-free outcome key, unlike hashing full one-hot state arrays.
        int card=prepared.sample(rng);prepared.pending=card;
        if(n.outcome_child[card]<0) {
            n.outcome_child[card]=create(DECISION,prepared.apply(n.action,rng),n.action);
            n.outcome_order.push_back(card);
        }
        ++n.weights[card];++n.weight_total;n.expanded=true;
        return n.outcome_child[card];
    }
    void backup() {
        for(auto it=path.rbegin();it!=path.rend();++it) {
            Node &n=nodes[*it];++n.visits;
            if(n.kind==DECISION) {
                std::array<double,2> total{};int visits=0;
                for(int g=0;g<n.groups.count;++g) if(n.children[g]>=0) {
                    const Node &child=nodes[n.children[g]];visits+=child.visits;
                    for(int p=0;p<2;++p) total[p]+=child.visits*child.value[p];
                }
                for(int p=0;p<2;++p) n.value[p]=(n.model[p]+total[p])/(1+visits);
            } else if(n.kind==CHANCE) {
                std::array<float,2> total{};
                for(int card:n.outcome_order) {
                    const Node &child=nodes[n.outcome_child[card]];
                    for(int p=0;p<2;++p) total[p]=float(double(total[p])+n.weights[card]*child.value[p]);
                }
                for(int p=0;p<2;++p) n.value[p]=total[p]/float(n.weight_total);
            }
        }
        ++completed;
    }
    void boundary_sample(Node &n,const std::array<float,2> &value) {
        ++n.samples;n.expanded=true;
        for(int p=0;p<2;++p) {n.sample_total[p]+=value[p];n.value[p]=n.sample_total[p]/float(n.samples);}
    }
    bool advance() {
        if(pending>=0) throw std::runtime_error("submit pending evaluation first");
        if(!nodes[0].expanded) {pending=0;request_state=root_state;return true;}
        while(completed<budget) {
            path.clear();int id=0;
            while(true) {
                path.push_back(id);Node &n=nodes[id];
                if(n.kind==BOUNDARY) {
                    if(n.cached && n.completed.game_over() && n.samples) {backup();break;}
                    State end;
                    if(n.cached) end=n.completed;
                    else {
                        end=n.state.apply(n.action,rng);
                        if(n.state.hidden()==0 && !n.state.random_action(n.action)) {n.completed=end;n.cached=true;}
                    }
                    if(end.game_over()) {boundary_sample(n,end.terminal_value());backup();break;}
                    request_state=end.next_round(rng);pending=id;return true;
                }
                if(n.kind==CHANCE) {id=outcome(n);continue;}
                if(!n.expanded) {request_state=n.state;pending=id;return true;}
                id=select(n);
            }
        }
        return false;
    }
    void submit(const float *values,const float *policy) {
        int id=pending;if(id<0) throw std::runtime_error("no pending evaluation");pending=-1;
        Node &n=nodes[id];
        if(n.kind==BOUNDARY) {
            int p=request_state.player();boundary_sample(n,{values[p],values[1-p]});backup();
        } else {
            try {expand(id,values,policy);}
            catch(const RecyclingRisk &) {
                rng.owner.attr("bit_generator").attr("state")=saved_rng;
                merge=false;completed=0;++restarts;nodes.clear();path.clear();
                nodes.emplace_back(DECISION,root_state,-1,false);return;
            }
            if(id!=0) backup();
        }
    }
    py::dict result() const {
        if(completed!=budget) throw std::runtime_error("search not complete");
        const Node &n=nodes[0];py::array_t<int64_t> visits(A);py::array_t<double> values({A,2});
        py::array_t<double> priors(A);py::array_t<float> target(A);
        std::fill(visits.mutable_data(),visits.mutable_data()+A,0);
        std::fill(values.mutable_data(),values.mutable_data()+2*A,0.);
        std::fill(priors.mutable_data(),priors.mutable_data()+A,0.);
        std::fill(target.mutable_data(),target.mutable_data()+A,0.f);
        for(int g=0;g<n.groups.count;++g) {
            int a=n.groups.rep[g],id=n.children[g];priors.mutable_data()[a]=n.priors[g];
            if(id>=0) {
                const Node &child=nodes[id];visits.mutable_data()[a]=child.visits;
                for(int p=0;p<2;++p) values.mutable_data()[2*a+p]=child.value[p];
                for(int j=0;j<A;++j) if(n.groups.group[j]==g) target.mutable_data()[j]=float(double(child.visits)/budget/n.groups.size[g]);
            }
        }
        py::dict d;d["visits"]=visits;d["values"]=values;d["priors"]=priors;
        d["value"]=n.value;d["target"]=target;d["groups"]=n.groups.group;
        d["nodes"]=nodes.size();d["restarts"]=restarts;return d;
    }
};

class Batch {
    Config config;
    int budget;
    std::vector<std::unique_ptr<Tree>> trees;
    std::vector<int> waiting;
public:
    Batch(int slots,py::dict c,int iterations):config(c),budget(iterations),trees(slots) {
        if(slots<1 || iterations<1) throw std::invalid_argument("positive slots and budget required");
    }
    void set(int slot,py::array_t<int16_t,py::array::c_style> state,py::object rng) {
        trees.at(slot)=std::make_unique<Tree>(checked_state(state),rng,config,budget);
    }
    void remove(int slot) {trees.at(slot).reset();}
    std::vector<int> done() const {
        std::vector<int> result;for(int i=0;i<int(trees.size());++i)
            if(trees[i] && trees[i]->completed==budget) result.push_back(i);
        return result;
    }
    py::tuple advance() {
        if(!waiting.empty()) throw std::runtime_error("batch evaluation pending");
        for(int i=0;i<int(trees.size());++i) if(trees[i] && trees[i]->completed<budget && trees[i]->advance()) waiting.push_back(i);
        int n=int(waiting.size());py::array_t<float> spatial({n,2,3,4,17}),nonspatial({n,NONSPATIAL}),masks({n,A});
        for(int i=0;i<n;++i) trees[waiting[i]]->request_state.encode(spatial.mutable_data()+i*SPATIAL,nonspatial.mutable_data()+i*NONSPATIAL,masks.mutable_data()+i*A);
        return py::make_tuple(spatial,nonspatial,masks);
    }
    py::array_t<int16_t> pending_states() const {
        py::array_t<int16_t> out({int(waiting.size()),PACK});
        for(int i=0;i<int(waiting.size());++i) trees[waiting[i]]->request_state.pack(out.mutable_data()+i*PACK);
        return out;
    }
    std::vector<int> pending_slots() const { return waiting; }
    void submit(py::array_t<float,py::array::c_style> values,py::array_t<float,py::array::c_style> policies) {
        if(values.size()!=int(waiting.size())*2 || policies.size()!=int(waiting.size())*A) throw std::invalid_argument("evaluation shape mismatch");
        for(int i=0;i<int(waiting.size());++i) trees[waiting[i]]->submit(values.data()+2*i,policies.data()+A*i);
        waiting.clear();
    }
    py::dict result(int slot) const {return trees.at(slot)->result();}
};

#include "model.hpp"

PYBIND11_MODULE(_native,m) {
    py::class_<Model>(m,"Model")
        .def(py::init<py::dict,int,int,int,bool,bool,bool>()).def("evaluate",&Model::evaluate);
    py::class_<Batch>(m,"Batch")
        .def(py::init<int,py::dict,int>()).def("set",&Batch::set).def("remove",&Batch::remove)
        .def("advance",&Batch::advance).def("submit",&Batch::submit).def("done",&Batch::done)
        .def("pending_states",&Batch::pending_states).def("pending_slots",&Batch::pending_slots).def("result",&Batch::result);
    m.def("apply",[](py::array_t<int16_t,py::array::c_style> state,int action,py::object rng){Random r(rng);return packed(checked_state(state).apply(action,r));});
    m.def("fresh",[](py::object rng){Random r(rng);return packed(State::fresh(r));});
    m.def("next_round",[](py::array_t<int16_t,py::array::c_style> state,py::object rng){Random r(rng);return packed(checked_state(state).next_round(r));});
    m.def("integers",[](py::object rng,int n,int count){Random r(rng);std::vector<int> out;for(int i=0;i<count;++i)out.push_back(r.integer(n));return out;});
    m.def("inspect",[](py::array_t<int16_t,py::array::c_style> state){auto s=checked_state(state);return py::make_tuple(s.legal(),s.round_scores(),s.totals(),s.game_over());});
    m.def("groups",[](py::array_t<int16_t,py::array::c_style> state,bool merge){Groups g(checked_state(state),merge);return std::vector<int>(g.group.begin(),g.group.end());});
}
