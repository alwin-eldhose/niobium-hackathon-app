// FleetGuard — operator side: keygen + encrypt the standardized fleet batch.
// Usage: fleet_client <batch_standardized.csv> <key_dir>
#include "common.hpp"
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
    std::string line; std::getline(in, line);                       // header
    std::vector<std::string> ids;
    std::vector<std::vector<double>> cols(kFeatures);
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line); std::string cell;
        std::getline(ss, cell, ','); ids.push_back(cell);
        for (int i = 0; i < kFeatures; ++i) { std::getline(ss, cell, ','); cols[i].push_back(std::stod(cell)); }
    }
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
