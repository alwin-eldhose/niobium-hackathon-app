// FleetGuard — operator side: decrypt the encrypted logits to scores.csv.
// Usage: fleet_decrypt <key_dir> <scores.csv>
#include "common.hpp"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <iomanip>

int main(int argc, char* argv[]) {
    if (argc < 3) { std::cerr << "usage: fleet_decrypt <key_dir> <scores.csv>\n"; return 2; }
    std::string dir = argv[1];
    CryptoContext<DCRTPoly> cc; PrivateKey<DCRTPoly> sk; Ciphertext<DCRTPoly> ct;
    Serial::DeserializeFromFile(dir + "/cc.bin", cc, SerType::BINARY);
    Serial::DeserializeFromFile(dir + "/sk.bin", sk, SerType::BINARY);
    if (!Serial::DeserializeFromFile(dir + "/ct_result.bin", ct, SerType::BINARY)) throw std::runtime_error("ct_result");
    std::vector<std::string> ids; { std::ifstream in(dir + "/ids.txt"); std::string s; while (std::getline(in, s)) if (!s.empty()) ids.push_back(s); }
    std::string idHdr = "robot_id"; { std::ifstream h(dir + "/idcols.txt"); std::getline(h, idHdr); }
    Plaintext pt; cc->Decrypt(sk, ct, &pt);
    pt->SetLength(ids.size());
    auto v = pt->GetRealPackedValue();
    std::ofstream o(argv[2]);
    o << idHdr << ",logit\n" << std::setprecision(10);
    for (size_t i = 0; i < ids.size(); ++i) o << ids[i] << "," << v[i] << "\n";
    std::cout << "Decrypted " << ids.size() << " scores to " << argv[2] << std::endl;
    return 0;
}
