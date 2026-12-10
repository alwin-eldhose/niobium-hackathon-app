// FleetGuard — operator side: keygen + encrypt the standardized fleet batch.
// Usage: fleet_client <batch_standardized.csv> <key_dir>
#include "common.hpp"
#include <algorithm>
#include <filesystem>
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

int main(int argc, char* argv[]) {
    if (argc < 3) { std::cerr << "usage: fleet_client <batch.csv> <key_dir>\n"; return 2; }
    std::string csv = argv[1], dir = argv[2];
    std::filesystem::create_directories(dir);

    std::ifstream in(csv);
    if (!in) throw std::runtime_error("cannot open " + csv);
    // Header-driven: id columns (robot_id, window_id) + features f1..f10 (contract), else the
    // first 10 non-id columns in order.
    std::string line; std::getline(in, line);
    std::vector<std::string> hdr; { std::stringstream hs(line); std::string c; while (std::getline(hs, c, ',')) hdr.push_back(c); }
    std::vector<int> idIdx, fIdx;
    for (int k = 0; k < (int)hdr.size(); ++k) if (hdr[k] == "robot_id" || hdr[k] == "window_id") idIdx.push_back(k);
    for (int i = 1; i <= kFeatures; ++i)
        for (int k = 0; k < (int)hdr.size(); ++k) if (hdr[k] == "f" + std::to_string(i)) fIdx.push_back(k);
    if ((int)fIdx.size() != kFeatures) {
        fIdx.clear();
        for (int k = 0; k < (int)hdr.size() && (int)fIdx.size() < kFeatures; ++k)
            if (std::find(idIdx.begin(), idIdx.end(), k) == idIdx.end()) fIdx.push_back(k);
    }
    if ((int)fIdx.size() != kFeatures || idIdx.empty()) throw std::runtime_error("need robot_id and 10 feature columns");
    std::vector<std::string> ids;
    std::vector<std::vector<double>> cols(kFeatures);
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cells; { std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) cells.push_back(c); }
        std::string id;
        for (size_t j = 0; j < idIdx.size(); ++j) id += (j ? "," : "") + cells[idIdx[j]];
        ids.push_back(id);
        for (int i = 0; i < kFeatures; ++i) cols[i].push_back(std::stod(cells[fIdx[i]]));
    }
    { std::ofstream h(dir + "/idcols.txt"); for (size_t j = 0; j < idIdx.size(); ++j) h << (j ? "," : "") << hdr[idIdx[j]]; h << "\n"; }
    std::cout << "Robots: " << ids.size() << ", features: " << kFeatures << std::endl;

    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecurityLevel(HEStd_NotSet);
    p.SetRingDim(65536);                 // required by Niobium hardware
    p.SetMultiplicativeDepth(2);         // s·f, then ·f
    p.SetScalingModSize(42);
    p.SetFirstModSize(57);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    if (ids.size() > 32768) throw std::runtime_error("max 32768 robots per batch");
    auto cc = GenCryptoContext(p);
    cc->Enable(PKE); cc->Enable(KEYSWITCH); cc->Enable(LEVELEDSHE); cc->Enable(ADVANCEDSHE);

    auto kp = cc->KeyGen();
    cc->EvalMultKeyGen(kp.secretKey);
    Serial::SerializeToFile(dir + "/cc.bin", cc, SerType::BINARY);
    Serial::SerializeToFile(dir + "/pk.bin", kp.publicKey, SerType::BINARY);
    Serial::SerializeToFile(dir + "/sk.bin", kp.secretKey, SerType::BINARY);
    std::ofstream mk(dir + "/mk.bin", std::ios::binary);
    cc->SerializeEvalMultKey(mk, SerType::BINARY);

    // Pad every batch to the full slot count (N/2 for ring dimension N), so the ciphertexts do not
    // depend on the number of robots. Padding slots hold 0 and are dropped again by fleet_decrypt.
    const size_t kSlots = cc->GetRingDimension() / 2;
    for (auto& c : cols) c.resize(kSlots, 0.0);
    for (int i = 0; i < kFeatures; ++i) {
        auto ct = cc->Encrypt(kp.publicKey, cc->MakeCKKSPackedPlaintext(cols[i]));
        if (!Serial::SerializeToFile(dir + "/ct_f" + std::to_string(i) + ".bin", ct, SerType::BINARY))
            throw std::runtime_error("failed to write ciphertext");
    }
    std::ofstream o(dir + "/ids.txt");
    for (auto& id : ids) o << id << "\n";
    std::cout << "Encrypted " << kFeatures << " feature ciphertexts to " << dir << "/" << std::endl;
    return 0;
}
