// FleetGuard — Fog side: evaluate the maintenance model on encrypted telemetry.
// Usage: fleet_server <key_dir> <model.txt> [--cpu | --hollow [--target=...]]
//   --cpu    plain OpenFHE, no recording
//   default  record the trace and replay it (local fhetch_sim, or the Fog under `fog submit`)
#include "common.hpp"
#include "niobium/compiler.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <chrono>
#include <functional>

int main(int argc, char* argv[]) {
    bool cpu = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu") cpu = true; else if (a.rfind("--", 0) != 0) pos.push_back(a);
    }
    if (pos.size() < 2) { std::cerr << "usage: fleet_server <key_dir> <model.txt> [--cpu|--hollow]\n"; return 2; }
    std::string dir = pos[0];
    Model m = load_model(pos[1]);

    if (!cpu) {
        niobium::compiler().init(argc, argv);
        niobium::compiler().set_program_info("fleetguard_server", "1.0", "FleetGuard encrypted maintenance score");
        niobium::compiler().set_build_info(__FILE__, __LINE__, __TIMESTAMP__);
        std::ifstream mf(pos[1]); std::stringstream ms; ms << mf.rdbuf();
        niobium::Compiler::CacheParameters params;
        params.push_back({"workload", "fleetguard"});
        params.push_back({"model", std::to_string(std::hash<std::string>{}(ms.str()))});
        niobium::compiler().cache_parameters(params);
    }

    CryptoContext<DCRTPoly> cc;
    if (!Serial::DeserializeFromFile(dir + "/cc.bin", cc, SerType::BINARY)) throw std::runtime_error("cc");
    std::vector<Ciphertext<DCRTPoly>> f(kFeatures);
    for (int i = 0; i < kFeatures; ++i)
        if (!Serial::DeserializeFromFile(dir + "/ct_f" + std::to_string(i) + ".bin", f[i], SerType::BINARY))
            throw std::runtime_error("ct_f" + std::to_string(i));
    { std::ifstream mk(dir + "/mk.bin", std::ios::binary);
      if (!cc->DeserializeEvalMultKey(mk, SerType::BINARY)) throw std::runtime_error("mk"); }

    auto t0 = std::chrono::steady_clock::now();
    Ciphertext<DCRTPoly> out;
    if (cpu) {
        out = cc->Compress(run_circuit(cc, m, f), 1);
    } else {
        niobium::compiler().capture_crypto_context(cc);
        for (int i = 0; i < kFeatures; ++i) niobium::compiler().tag_input("f" + std::to_string(i), f[i]);
        niobium::compiler().tag_keys(cc);
        if (!niobium::compiler().is_cache_valid()) {
            bool hollow = niobium::compiler().is_hollow_mode();
            niobium::compiler().enable_hollow_mode(hollow);
            niobium::compiler().start();
            auto r = cc->Compress(run_circuit(cc, m, f), 1);
            niobium::compiler().probe("logit", r);
            niobium::compiler().stop();
            niobium::compiler().enable_hollow_mode(false);
        }
        if (!niobium::compiler().replay()) { std::cerr << "[ERROR] replay failed\n"; return 1; }
        if (!niobium::compiler().result(cc, "logit", out)) { std::cerr << "[ERROR] no result\n"; return 1; }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!Serial::SerializeToFile(dir + "/ct_result.bin", out, SerType::BINARY)) return 1;
    std::ofstream(dir + "/server_seconds.txt") << secs << "\n";
    std::cout << "Encrypted scores written to " << dir << "/ct_result.bin (" << secs << " s)" << std::endl;
    return 0;
}
