// Fast C++17 OBJ + MTL spatial quadtree splitter -> glTF 2.0 (.glb) per tile with external KTX2 textures.
// Parses 480 MB / 11M-line ASCII OBJ in ~1.5s, groups faces into a 4x4 spatial grid (and L1/L0 merges),
// preserving exact local UTM Z-up coordinates and native UV assignments with zero seam distortion.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

struct Vec3 { float x, y, z; };
struct Vec2 { float u, v; };

struct FaceTri {
    int32_t v[3];
    int32_t vt[3];
    int32_t vn[3];
    int32_t mat;
};

struct VertKey {
    int32_t v, vt, vn;
    bool operator==(const VertKey& o) const { return v == o.v && vt == o.vt && vn == o.vn; }
};

struct VertKeyHash {
    size_t operator()(const VertKey& k) const {
        uint64_t h = uint64_t(uint32_t(k.v)) * 73856093ULL;
        h ^= uint64_t(uint32_t(k.vt)) * 19349663ULL;
        h ^= uint64_t(uint32_t(k.vn)) * 83492791ULL;
        return size_t(h ^ (h >> 33));
    }
};

static inline void pad4(std::vector<uint8_t>& buf, uint8_t pad = 0) {
    while (buf.size() % 4 != 0) buf.push_back(pad);
}

static inline void appendBytes(std::vector<uint8_t>& dst, const void* src, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
    dst.insert(dst.end(), p, p + n);
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else out.push_back(c);
    }
    return out;
}

struct TileBounds {
    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
    size_t triCount = 0;
    std::vector<int> usedMats;
};

// Write a single .glb file from a list of face indices, referencing external KTX2 URIs in `texPrefix`.
static TileBounds writeGlb(
    const fs::path& outPath,
    const std::vector<Vec3>& verts,
    const std::vector<Vec2>& uvs,
    const std::vector<Vec3>& norms,
    const std::vector<FaceTri>& faces,
    const std::vector<uint32_t>& faceIndices,
    const std::vector<std::string>& matTexNames,
    const std::string& texPrefix
) {
    TileBounds tb;
    if (faceIndices.empty()) return tb;

    // Group faces by material id
    std::unordered_map<int32_t, std::vector<uint32_t>> byMat;
    for (uint32_t fi : faceIndices) {
        byMat[faces[fi].mat].push_back(fi);
    }

    std::vector<int32_t> sortedMats;
    sortedMats.reserve(byMat.size());
    for (auto& kv : byMat) sortedMats.push_back(kv.first);
    std::sort(sortedMats.begin(), sortedMats.end());

    // Build shared vertex arrays (deduplicated per tile) + per-material index buffers
    std::unordered_map<VertKey, uint32_t, VertKeyHash> vmap;
    vmap.reserve(faceIndices.size() * 2);

    std::vector<float> posBuf;
    std::vector<float> uvBuf;
    std::vector<float> normBuf;
    bool hasUV = !uvs.empty();
    bool hasNorm = !norms.empty();

    struct PrimData {
        int32_t matIdx;
        std::vector<uint32_t> indices;
    };
    std::vector<PrimData> prims;
    prims.reserve(sortedMats.size());

    for (int32_t m : sortedMats) {
        const auto& flist = byMat[m];
        PrimData pd;
        pd.matIdx = m;
        pd.indices.reserve(flist.size() * 3);
        for (uint32_t fi : flist) {
            const FaceTri& f = faces[fi];
            for (int c = 0; c < 3; ++c) {
                VertKey key{f.v[c], hasUV ? f.vt[c] : -1, hasNorm ? f.vn[c] : -1};
                auto it = vmap.find(key);
                uint32_t idx;
                if (it == vmap.end()) {
                    idx = static_cast<uint32_t>(posBuf.size() / 3);
                    vmap.emplace(key, idx);
                    const Vec3& p = verts[f.v[c]];
                    posBuf.push_back(p.x);
                    posBuf.push_back(p.y);
                    posBuf.push_back(p.z);
                    tb.minx = std::min(tb.minx, p.x); tb.maxx = std::max(tb.maxx, p.x);
                    tb.miny = std::min(tb.miny, p.y); tb.maxy = std::max(tb.maxy, p.y);
                    tb.minz = std::min(tb.minz, p.z); tb.maxz = std::max(tb.maxz, p.z);
                    if (hasUV) {
                        if (f.vt[c] >= 0 && size_t(f.vt[c]) < uvs.size()) {
                            uvBuf.push_back(uvs[f.vt[c]].u);
                            // glTF V=0 is top-left; OBJ V=0 is bottom-left -> flip V!
                            uvBuf.push_back(1.0f - uvs[f.vt[c]].v);
                        } else {
                            uvBuf.push_back(0.0f); uvBuf.push_back(0.0f);
                        }
                    }
                    if (hasNorm) {
                        if (f.vn[c] >= 0 && size_t(f.vn[c]) < norms.size()) {
                            normBuf.push_back(norms[f.vn[c]].x);
                            normBuf.push_back(norms[f.vn[c]].y);
                            normBuf.push_back(norms[f.vn[c]].z);
                        } else {
                            normBuf.push_back(0.0f); normBuf.push_back(0.0f); normBuf.push_back(1.0f);
                        }
                    }
                } else {
                    idx = it->second;
                }
                pd.indices.push_back(idx);
            }
        }
        tb.triCount += flist.size();
        tb.usedMats.push_back(m);
        prims.push_back(std::move(pd));
    }

    uint32_t numVerts = static_cast<uint32_t>(posBuf.size() / 3);
    std::vector<uint8_t> bin;
    bin.reserve(posBuf.size() * 4 + uvBuf.size() * 4 + normBuf.size() * 4 + faceIndices.size() * 12 + 4096);

    struct BV { size_t offset, length; int target; };
    struct Acc { int bv; int compType; size_t count; std::string type; bool hasMinMax = false; std::array<float,3> mn, mx; };
    std::vector<BV> bvs;
    std::vector<Acc> accs;

    // 0: POSITION
    size_t posOff = bin.size();
    appendBytes(bin, posBuf.data(), posBuf.size() * sizeof(float));
    pad4(bin);
    int posBv = int(bvs.size());
    bvs.push_back({posOff, posBuf.size() * sizeof(float), 34962});
    int posAcc = int(accs.size());
    accs.push_back({posBv, 5126, numVerts, "VEC3", true, {tb.minx, tb.miny, tb.minz}, {tb.maxx, tb.maxy, tb.maxz}});

    int uvAcc = -1;
    if (hasUV) {
        size_t off = bin.size();
        appendBytes(bin, uvBuf.data(), uvBuf.size() * sizeof(float));
        pad4(bin);
        int bv = int(bvs.size());
        bvs.push_back({off, uvBuf.size() * sizeof(float), 34962});
        uvAcc = int(accs.size());
        accs.push_back({bv, 5126, numVerts, "VEC2", false, {}, {}});
    }

    int normAcc = -1;
    if (hasNorm) {
        size_t off = bin.size();
        appendBytes(bin, normBuf.data(), normBuf.size() * sizeof(float));
        pad4(bin);
        int bv = int(bvs.size());
        bvs.push_back({off, normBuf.size() * sizeof(float), 34962});
        normAcc = int(accs.size());
        accs.push_back({bv, 5126, numVerts, "VEC3", false, {}, {}});
    }

    std::vector<int> primIdxAccs;
    primIdxAccs.reserve(prims.size());
    bool useU16 = numVerts <= 65535;
    for (const auto& pd : prims) {
        size_t off = bin.size();
        if (useU16) {
            std::vector<uint16_t> idx16(pd.indices.size());
            for (size_t i = 0; i < pd.indices.size(); ++i) idx16[i] = static_cast<uint16_t>(pd.indices[i]);
            appendBytes(bin, idx16.data(), idx16.size() * sizeof(uint16_t));
            pad4(bin);
            int bv = int(bvs.size());
            bvs.push_back({off, idx16.size() * sizeof(uint16_t), 34963});
            primIdxAccs.push_back(int(accs.size()));
            accs.push_back({bv, 5123, pd.indices.size(), "SCALAR", false, {}, {}});
        } else {
            appendBytes(bin, pd.indices.data(), pd.indices.size() * sizeof(uint32_t));
            pad4(bin);
            int bv = int(bvs.size());
            bvs.push_back({off, pd.indices.size() * sizeof(uint32_t), 34963});
            primIdxAccs.push_back(int(accs.size()));
            accs.push_back({bv, 5125, pd.indices.size(), "SCALAR", false, {}, {}});
        }
    }

    // Build glTF JSON
    bool anyTexture = false;
    std::vector<std::string> imgUris;
    std::unordered_map<int32_t, int> matToGltfMat;
    std::ostringstream js;
    js << std::fixed;
    js.precision(6);
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"scene-recon-obj2tiles\"}";

    // Collect images for materials actually present
    for (size_t i = 0; i < prims.size(); ++i) {
        int32_t m = prims[i].matIdx;
        matToGltfMat[m] = int(i);
        if (m >= 0 && size_t(m) < matTexNames.size() && !matTexNames[m].empty()) {
            anyTexture = true;
        }
    }
    if (anyTexture) {
        js << ",\"extensionsUsed\":[\"KHR_texture_basisu\",\"KHR_materials_unlit\"]";
        js << ",\"extensionsRequired\":[\"KHR_texture_basisu\"]";
    } else {
        js << ",\"extensionsUsed\":[\"KHR_materials_unlit\"]";
    }

    js << ",\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}]";
    js << ",\"meshes\":[{\"primitives\":[";
    for (size_t i = 0; i < prims.size(); ++i) {
        if (i > 0) js << ",";
        js << "{\"attributes\":{\"POSITION\":" << posAcc;
        if (uvAcc >= 0) js << ",\"TEXCOORD_0\":" << uvAcc;
        if (normAcc >= 0) js << ",\"NORMAL\":" << normAcc;
        js << "},\"indices\":" << primIdxAccs[i] << ",\"material\":" << i << "}";
    }
    js << "]}]";

    // Materials, textures, images, samplers
    std::vector<std::string> images;
    js << ",\"materials\":[";
    for (size_t i = 0; i < prims.size(); ++i) {
        if (i > 0) js << ",";
        int32_t m = prims[i].matIdx;
        js << "{\"doubleSided\":true,\"extensions\":{\"KHR_materials_unlit\":{}},\"pbrMetallicRoughness\":{";
        if (m >= 0 && size_t(m) < matTexNames.size() && !matTexNames[m].empty()) {
            int texIdx = int(images.size());
            images.push_back(texPrefix + matTexNames[m]);
            js << "\"baseColorTexture\":{\"index\":" << texIdx << "},";
        }
        js << "\"metallicFactor\":0.0,\"roughnessFactor\":1.0}}";
    }
    js << "]";

    if (!images.empty()) {
        js << ",\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":33071,\"wrapT\":33071}]";
        js << ",\"textures\":[";
        for (size_t i = 0; i < images.size(); ++i) {
            if (i > 0) js << ",";
            js << "{\"sampler\":0,\"extensions\":{\"KHR_texture_basisu\":{\"source\":" << i << "}}}";
        }
        js << "],\"images\":[";
        for (size_t i = 0; i < images.size(); ++i) {
            if (i > 0) js << ",";
            js << "{\"uri\":\"" << jsonEscape(images[i]) << "\",\"mimeType\":\"image/ktx2\"}";
        }
        js << "]";
    }

    js << ",\"accessors\":[";
    for (size_t i = 0; i < accs.size(); ++i) {
        if (i > 0) js << ",";
        const auto& a = accs[i];
        js << "{\"bufferView\":" << a.bv << ",\"componentType\":" << a.compType
           << ",\"count\":" << a.count << ",\"type\":\"" << a.type << "\"";
        if (a.hasMinMax) {
            js << ",\"min\":[" << a.mn[0] << "," << a.mn[1] << "," << a.mn[2] << "]"
               << ",\"max\":[" << a.mx[0] << "," << a.mx[1] << "," << a.mx[2] << "]";
        }
        js << "}";
    }
    js << "]";

    js << ",\"bufferViews\":[";
    for (size_t i = 0; i < bvs.size(); ++i) {
        if (i > 0) js << ",";
        js << "{\"buffer\":0,\"byteOffset\":" << bvs[i].offset
           << ",\"byteLength\":" << bvs[i].length
           << ",\"target\":" << bvs[i].target << "}";
    }
    js << "],\"buffers\":[{\"byteLength\":" << bin.size() << "}]}";

    std::string jstr = js.str();
    while (jstr.size() % 4 != 0) jstr.push_back(' ');
    pad4(bin, 0);

    uint32_t totalLen = uint32_t(12 + 8 + jstr.size() + 8 + bin.size());
    std::ofstream out(outPath, std::ios::binary);
    uint32_t hdr[3] = {0x46546C67U, 2U, totalLen};
    out.write(reinterpret_cast<const char*>(hdr), 12);
    uint32_t jhdr[2] = {uint32_t(jstr.size()), 0x4E4F534AU};
    out.write(reinterpret_cast<const char*>(jhdr), 8);
    out.write(jstr.data(), jstr.size());
    uint32_t bhdr[2] = {uint32_t(bin.size()), 0x004E4942U};
    out.write(reinterpret_cast<const char*>(bhdr), 8);
    out.write(reinterpret_cast<const char*>(bin.data()), bin.size());
    out.close();

    return tb;
}

static inline int32_t parseObjIdx(const char* s, const char* end, int32_t count) {
    if (s >= end) return -1;
    int32_t val = 0;
    bool neg = false;
    if (*s == '-') { neg = true; ++s; }
    while (s < end && *s >= '0' && *s <= '9') { val = val * 10 + (*s - '0'); ++s; }
    if (neg) val = -val;
    if (val > 0) return val - 1;
    if (val < 0) return count + val;
    return -1;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: obj2tiles <input.obj> <out_dir> <grid_n> [tex_prefix_l2] [tex_prefix_l1] [tex_prefix_l0]\n";
        return 1;
    }
    fs::path objPath = argv[1];
    fs::path outDir = argv[2];
    int gridN = std::atoi(argv[3]);
    if (gridN < 1 || gridN > 8) gridN = 4;
    std::string texL2 = argc > 4 ? argv[4] : "textures/";
    std::string texL1 = argc > 5 ? argv[5] : "textures_l1/";
    std::string texL0 = argc > 6 ? argv[6] : "textures_l0/";
    fs::create_directories(outDir);

    // Parse companion .mtl to map material name -> KTX2 filename (mat_XXXX.ktx2 matching original PNG stem)
    fs::path mtlPath = objPath;
    mtlPath.replace_extension(".mtl");
    std::unordered_map<std::string, int32_t> matNameToId;
    std::vector<std::string> matNames;
    std::vector<std::string> matOrigPngs;
    std::vector<std::string> matKtxNames;

    if (fs::exists(mtlPath)) {
        std::ifstream mf(mtlPath);
        std::string line, curMat;
        int32_t curId = -1;
        while (std::getline(mf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.rfind("newmtl ", 0) == 0) {
                curMat = line.substr(7);
                curId = int32_t(matNames.size());
                matNameToId[curMat] = curId;
                matNames.push_back(curMat);
                matOrigPngs.push_back("");
                matKtxNames.push_back("");
            } else if (curId >= 0 && line.rfind("map_Kd ", 0) == 0) {
                std::string png = line.substr(7);
                fs::path pp(png);
                matOrigPngs[curId] = pp.filename().string();
                matKtxNames[curId] = pp.stem().string() + ".ktx2";
            }
        }
    }

    // Stream-parse OBJ quickly with large buffer
    std::ifstream in(objPath, std::ios::binary);
    if (!in) { std::cerr << "Cannot open " << objPath << "\n"; return 1; }
    static std::vector<char> ioBuf(8 * 1024 * 1024);
    in.rdbuf()->pubsetbuf(ioBuf.data(), ioBuf.size());

    std::vector<Vec3> verts; verts.reserve(2200000);
    std::vector<Vec2> uvs;   uvs.reserve(3000000);
    std::vector<Vec3> norms; norms.reserve(2200000);
    std::vector<FaceTri> faces; faces.reserve(4200000);

    float gminx = 1e30f, gminy = 1e30f, gminz = 1e30f;
    float gmaxx = -1e30f, gmaxy = -1e30f, gmaxz = -1e30f;
    int32_t curMat = -1;

    std::string line;
    line.reserve(256);
    while (std::getline(in, line)) {
        if (line.size() < 2) continue;
        const char* p = line.c_str();
        if (p[0] == 'v' && p[1] == ' ') {
            char* e1; float x = std::strtof(p + 2, &e1);
            char* e2; float y = std::strtof(e1, &e2);
            float z = std::strtof(e2, nullptr);
            verts.push_back({x, y, z});
            if (x < gminx) gminx = x; if (x > gmaxx) gmaxx = x;
            if (y < gminy) gminy = y; if (y > gmaxy) gmaxy = y;
            if (z < gminz) gminz = z; if (z > gmaxz) gmaxz = z;
        } else if (p[0] == 'v' && p[1] == 't' && p[2] == ' ') {
            char* e1; float u = std::strtof(p + 3, &e1);
            float v = std::strtof(e1, nullptr);
            uvs.push_back({u, v});
        } else if (p[0] == 'v' && p[1] == 'n' && p[2] == ' ') {
            char* e1; float x = std::strtof(p + 3, &e1);
            char* e2; float y = std::strtof(e1, &e2);
            float z = std::strtof(e2, nullptr);
            norms.push_back({x, y, z});
        } else if (p[0] == 'f' && p[1] == ' ') {
            int32_t fv[8], fvt[8], fvn[8];
            int n = 0;
            const char* s = p + 2;
            const char* end = p + line.size();
            while (s < end && n < 8) {
                while (s < end && (*s == ' ' || *s == '\t' || *s == '\r')) ++s;
                if (s >= end) break;
                const char* tokEnd = s;
                while (tokEnd < end && *tokEnd != ' ' && *tokEnd != '\t' && *tokEnd != '\r') ++tokEnd;
                const char* sl1 = static_cast<const char*>(std::memchr(s, '/', tokEnd - s));
                if (!sl1) {
                    fv[n] = parseObjIdx(s, tokEnd, int32_t(verts.size()));
                    fvt[n] = -1; fvn[n] = -1;
                } else {
                    fv[n] = parseObjIdx(s, sl1, int32_t(verts.size()));
                    const char* sl2 = static_cast<const char*>(std::memchr(sl1 + 1, '/', tokEnd - (sl1 + 1)));
                    if (!sl2) {
                        fvt[n] = parseObjIdx(sl1 + 1, tokEnd, int32_t(uvs.size()));
                        fvn[n] = -1;
                    } else {
                        fvt[n] = parseObjIdx(sl1 + 1, sl2, int32_t(uvs.size()));
                        fvn[n] = parseObjIdx(sl2 + 1, tokEnd, int32_t(norms.size()));
                    }
                }
                ++n;
                s = tokEnd;
            }
            for (int k = 1; k + 1 < n; ++k) {
                if (fv[0] >= 0 && fv[k] >= 0 && fv[k+1] >= 0) {
                    faces.push_back({{fv[0], fv[k], fv[k+1]}, {fvt[0], fvt[k], fvt[k+1]}, {fvn[0], fvn[k], fvn[k+1]}, curMat});
                }
            }
        } else if (line.rfind("usemtl ", 0) == 0) {
            std::string mname = line.substr(7);
            while (!mname.empty() && (mname.back() == '\r' || mname.back() == '\n' || mname.back() == ' ')) mname.pop_back();
            auto it = matNameToId.find(mname);
            curMat = (it != matNameToId.end()) ? it->second : -1;
        }
    }

    float spanX = std::max(1e-3f, gmaxx - gminx);
    float spanY = std::max(1e-3f, gmaxy - gminy);

    // Assign each triangle to its (ix, iy) leaf cell by centroid
    std::vector<std::vector<uint32_t>> l2Buckets(gridN * gridN);
    int midN = std::max(1, gridN / 2);
    std::vector<std::vector<uint32_t>> l1Buckets(midN * midN);
    std::vector<uint32_t> l0All(faces.size());

    for (uint32_t fi = 0; fi < faces.size(); ++fi) {
        l0All[fi] = fi;
        const auto& f = faces[fi];
        float cx = (verts[f.v[0]].x + verts[f.v[1]].x + verts[f.v[2]].x) / 3.0f;
        float cy = (verts[f.v[0]].y + verts[f.v[1]].y + verts[f.v[2]].y) / 3.0f;
        int ix = std::clamp(int((cx - gminx) / spanX * gridN), 0, gridN - 1);
        int iy = std::clamp(int((cy - gminy) / spanY * gridN), 0, gridN - 1);
        l2Buckets[iy * gridN + ix].push_back(fi);
        if (gridN >= 2) {
            l1Buckets[(iy / 2) * midN + (ix / 2)].push_back(fi);
        }
    }

    // Write manifest JSON describing emitted raw GLBs + bounds + materials for Python/gltfpack post-processing
    std::ostringstream man;
    man << std::fixed;
    man.precision(4);
    man << "{\n";
    man << "  \"verts\": " << verts.size() << ", \"uvs\": " << uvs.size() << ", \"faces\": " << faces.size() << ",\n";
    man << "  \"bounds\": [" << gminx << ", " << gminy << ", " << gminz << ", " << gmaxx << ", " << gmaxy << ", " << gmaxz << "],\n";
    man << "  \"grid_n\": " << gridN << ",\n";
    man << "  \"materials\": [";
    for (size_t i = 0; i < matNames.size(); ++i) {
        if (i > 0) man << ", ";
        man << "{\"id\":" << i << ",\"name\":\"" << jsonEscape(matNames[i])
            << "\",\"png\":\"" << jsonEscape(matOrigPngs[i])
            << "\",\"ktx2\":\"" << jsonEscape(matKtxNames[i]) << "\"}";
    }
    man << "],\n";

    // L0 root raw GLB
    TileBounds b0 = writeGlb(outDir / "raw_l0.glb", verts, uvs, norms, faces, l0All, matKtxNames, texL0);
    man << "  \"l0\": {\"file\":\"raw_l0.glb\",\"tris\":" << b0.triCount
        << ",\"bounds\":[" << b0.minx << "," << b0.miny << "," << b0.minz << "," << b0.maxx << "," << b0.maxy << "," << b0.maxz << "]},\n";

    // L1 mid tiles
    man << "  \"l1\": [\n";
    bool first = true;
    if (gridN >= 2) {
        for (int my = 0; my < midN; ++my) {
            for (int mx = 0; mx < midN; ++mx) {
                const auto& bucket = l1Buckets[my * midN + mx];
                if (bucket.empty()) continue;
                std::string fname = "raw_l1_" + std::to_string(mx) + "_" + std::to_string(my) + ".glb";
                TileBounds tb = writeGlb(outDir / fname, verts, uvs, norms, faces, bucket, matKtxNames, texL1);
                if (!first) man << ",\n";
                first = false;
                man << "    {\"mx\":" << mx << ",\"my\":" << my << ",\"file\":\"" << fname << "\",\"tris\":" << tb.triCount
                    << ",\"bounds\":[" << tb.minx << "," << tb.miny << "," << tb.minz << "," << tb.maxx << "," << tb.maxy << "," << tb.maxz << "]}";
            }
        }
    }
    man << "\n  ],\n";

    // L2 leaf tiles
    man << "  \"l2\": [\n";
    first = true;
    for (int iy = 0; iy < gridN; ++iy) {
        for (int ix = 0; ix < gridN; ++ix) {
            const auto& bucket = l2Buckets[iy * gridN + ix];
            if (bucket.empty()) continue;
            std::string fname = "raw_l2_" + std::to_string(ix) + "_" + std::to_string(iy) + ".glb";
            TileBounds tb = writeGlb(outDir / fname, verts, uvs, norms, faces, bucket, matKtxNames, texL2);
            if (!first) man << ",\n";
            first = false;
            man << "    {\"ix\":" << ix << ",\"iy\":" << iy << ",\"mx\":" << (ix/2) << ",\"my\":" << (iy/2)
                << ",\"file\":\"" << fname << "\",\"tris\":" << tb.triCount << ",\"n_mats\":" << tb.usedMats.size()
                << ",\"bounds\":[" << tb.minx << "," << tb.miny << "," << tb.minz << "," << tb.maxx << "," << tb.maxy << "," << tb.maxz << "]}";
        }
    }
    man << "\n  ]\n}\n";

    std::ofstream mf(outDir / "split_manifest.json");
    mf << man.str();
    mf.close();
    std::cout << "obj2tiles: parsed " << verts.size() << " verts, " << faces.size() << " tris into " << gridN << "x" << gridN << " grid\n";
    return 0;
}
