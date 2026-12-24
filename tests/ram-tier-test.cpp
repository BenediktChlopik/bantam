// Functional test of patch 06 (RAM tier of the MoE cache): the logits must not depend on where an expert is read from.
// usage: ram-tier-test MODEL.gguf [GPU-CACHE-KIB RAM-MIB]    (a small MoE model with its experts kept in host memory, any GPU backend)
// The model is decoded token by token, as one large batch, and token by token again, so the experts go through the GPU
// cache, the RAM tier, the mapping and the large-batch path.
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static size_t cache_kib = 1536;

static std::vector<float> run(const char * path, const char * ram_mib, const char * prefetch, const char * profile) {
    setenv("LLAMA_MOE_CACHE_RAM_MIB", ram_mib, 1);
    setenv("LLAMA_MOE_CACHE_PREFETCH", prefetch, 1);
    setenv("LLAMA_MOE_CACHE_RAM_PROFILE", profile, 1);

    const llama_model_tensor_buft_override overrides[] = {
        { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = overrides;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (model == nullptr) { exit(1); }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx    = 512;
    cp.n_batch  = 512;
    cp.n_ubatch = 64; // more than 32 tokens: the large-batch path
    cp.moe_cache_size = cache_kib*1024;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { exit(1); }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out;
    llama_pos pos = 0;
    auto decode = [&](int n) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = (llama_token) (((uint32_t) (pos + i)*2654435761u >> 8) % n_vocab);
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i == n - 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        const float * l = llama_get_logits_ith(ctx, n - 1);
        out.insert(out.end(), l, l + n_vocab);
        pos += n;
        llama_batch_free(b);
    };
    for (int i = 0; i < 48; ++i) { decode(1); }
    decode(128);
    for (int i = 0; i < 48; ++i) { decode(1); }

    llama_free(ctx);
    llama_model_free(model);
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 4) { fprintf(stderr, "usage: %s MODEL.gguf [GPU-CACHE-KIB RAM-MIB]\n", argv[0]); return 2; }
    if (argc == 4) { cache_kib = atoi(argv[2]); }
    const char * ram = argc == 4 ? argv[3] : "8";
    llama_backend_init();
    const std::string profile = std::string(argv[1]) + ".profile";
    remove(profile.c_str());
    const auto ref = run(argv[1], "0", "0", "");
    struct { const char * name; const char * ram; const char * pf; const char * prof; } cases[] = {
        { "small RAM tier",                       ram,    "0", "" },
        { "small RAM tier, prefetch",             ram,    "4", profile.c_str() },
        { "small RAM tier, prefetch, warm start", ram,    "4", profile.c_str() },
        { "RAM tier holds all experts",           "4096", "4", "" },
    };
    bool ok = true;
    for (const auto & c : cases) {
        const auto res = run(argv[1], c.ram, c.pf, c.prof);
        double diff = res.size() == ref.size() ? 0.0 : INFINITY;
        bool finite = true;
        for (size_t i = 0; i < ref.size() && i < res.size(); ++i) {
            finite = finite && std::isfinite(res[i]) && std::isfinite(ref[i]);
            diff = std::fmax(diff, std::fabs(res[i] - ref[i]));
        }
        const bool pass = finite && diff == 0.0;
        printf("%-4s %s: max logit difference %g\n", pass ? "ok" : "FAIL", c.name, diff);
        ok = ok && pass;
    }
    return ok ? 0 : 1;
}
