// FleetGuard — shared CKKS parameters and the encrypted circuit.
// logit = bias + Σ_i f_i·(w_i + s_i·f_i)   (= bias + Σ w_i f_i + s_i f_i², depth 2)
#pragma once
#include "openfhe.h"
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace lbcrypto;

constexpr int kFeatures = 10;

struct Model { double bias = 0; std::vector<double> w, s; };

// model.txt: line 1 = bias, then one "w s" pair per feature (written by fhe/prepare.py).
inline Model load_model(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Model m; in >> m.bias;
    double w, s;
    while (in >> w >> s) { m.w.push_back(w); m.s.push_back(s); }
    if ((int)m.w.size() != kFeatures) throw std::runtime_error("model.txt must hold 10 (w s) pairs");
    return m;
}

inline Ciphertext<DCRTPoly> run_circuit(CryptoContext<DCRTPoly>& cc, const Model& m,
                                        const std::vector<Ciphertext<DCRTPoly>>& f) {
    Ciphertext<DCRTPoly> acc;
    for (int i = 0; i < kFeatures; ++i) {
        auto t = cc->EvalMult(f[i], m.s[i]);   // s_i·f_i          (level 1)
        t = cc->EvalAdd(t, m.w[i]);            // w_i + s_i·f_i
        t = cc->EvalMult(t, f[i]);             // f_i·(w_i + s_i·f_i) (level 2)
        acc = (i == 0) ? t : cc->EvalAdd(acc, t);
    }
    return cc->EvalAdd(acc, m.bias);
}
