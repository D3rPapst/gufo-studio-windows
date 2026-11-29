// Hi3D: decoded points -> mesh (see mesh_extract.hpp).
// The FlexiCubes part follows nv-tlabs/FlexiCubes as modified in the Hi3D package
// (Apache License 2.0, Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES); this is a
// C++ re-implementation of that inference path, tables in flexicubes_tables.inc.
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/mesh_extract.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <unordered_map>

namespace gufo::hi3d {
namespace {

#include "src/models/hi3d/flexicubes_tables.inc"

constexpr int kCubeEdges[24] = {0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4};
constexpr int kCubeCorners[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                                    {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};

}  // namespace

Mesh flexicubes(const std::vector<float>& vertices, const std::vector<float>& scalar,
                const std::vector<std::array<std::int32_t, 8>>& cubes, const std::vector<Coord>& cube_coords, int res) {
    Mesh mesh;
    const std::size_t nc = cubes.size();
    // 1. Surface cubes and case ids (bit k = corner k inside).
    std::vector<std::size_t> surf;
    std::vector<int> case_id;
    for (std::size_t c = 0; c < nc; ++c) {
        int id = 0, inside = 0;
        for (int k = 0; k < 8; ++k)
            if (scalar[static_cast<std::size_t>(cubes[c][static_cast<std::size_t>(k)])] < 0.f) {
                id |= 1 << k;
                ++inside;
            }
        if (inside > 0 && inside < 8) {
            surf.push_back(c);
            case_id.push_back(id);
        }
    }
    const std::size_t ns = surf.size();
    if (ns == 0) return mesh;

    // 2. Ambiguous cases (C16 / C19): invert when the neighbour across the ambiguous face is
    // ambiguous too. Candidates: check_table[case][0] == 1 and the neighbour inside the grid.
    {
        std::vector<std::size_t> cand;   // index into surf
        std::vector<std::int64_t> keys, adj_keys;
        for (std::size_t i = 0; i < ns; ++i) {
            const signed char* cfg = kCheckTable[case_id[i]];
            if (cfg[0] != 1) continue;
            const Coord& p = cube_coords[surf[i]];
            const int ax = p.x + cfg[1], ay = p.y + cfg[2], az = p.z + cfg[3];
            if (ax < 0 || ay < 0 || az < 0 || ax >= res || ay >= res || az >= res) continue;
            cand.push_back(i);
            keys.push_back((static_cast<std::int64_t>(p.x) * res + p.y) * res + p.z);
            adj_keys.push_back((static_cast<std::int64_t>(ax) * res + ay) * res + az);
        }
        std::vector<std::int64_t> sorted = keys;
        std::sort(sorted.begin(), sorted.end());
        std::vector<int> new_case = case_id;
        for (std::size_t j = 0; j < cand.size(); ++j)
            if (std::binary_search(sorted.begin(), sorted.end(), adj_keys[j]))
                new_case[cand[j]] = kCheckTable[case_id[cand[j]]][4];
        case_id = std::move(new_case);
    }

    // 3. Edges of the surface cubes: unique (a, b) pairs, counts, sign-changing ones numbered.
    const std::size_t ne = ns * 12;
    std::vector<std::uint64_t> edge_key(ne);
    const std::uint64_t nv = vertices.size() / 3;
    for (std::size_t i = 0; i < ns; ++i)
        for (int e = 0; e < 12; ++e) {
            const auto a = static_cast<std::uint64_t>(cubes[surf[i]][static_cast<std::size_t>(kCubeEdges[2 * e])]);
            const auto b = static_cast<std::uint64_t>(cubes[surf[i]][static_cast<std::size_t>(kCubeEdges[2 * e + 1])]);
            edge_key[i * 12 + static_cast<std::size_t>(e)] = a * nv + b;
        }
    std::vector<std::uint64_t> uniq = edge_key;
    std::sort(uniq.begin(), uniq.end());
    std::vector<std::uint32_t> uniq_count;
    {
        std::vector<std::uint64_t> u;
        for (std::size_t i = 0; i < uniq.size();) {
            std::size_t j = i;
            while (j < uniq.size() && uniq[j] == uniq[i]) ++j;
            u.push_back(uniq[i]);
            uniq_count.push_back(static_cast<std::uint32_t>(j - i));
            i = j;
        }
        uniq = std::move(u);
    }
    std::vector<std::int32_t> mapping(uniq.size(), -1);
    std::vector<std::array<std::uint32_t, 2>> surf_edges;
    for (std::size_t u = 0; u < uniq.size(); ++u) {
        const auto a = static_cast<std::uint32_t>(uniq[u] / nv), b = static_cast<std::uint32_t>(uniq[u] % nv);
        if ((scalar[a] < 0.f) != (scalar[b] < 0.f)) {
            mapping[u] = static_cast<std::int32_t>(surf_edges.size());
            surf_edges.push_back({a, b});
        }
    }
    std::vector<std::int32_t> idx_map(ne);
    std::vector<std::uint32_t> counts(ne);
    for (std::size_t k = 0; k < ne; ++k) {
        const std::size_t u = static_cast<std::size_t>(std::lower_bound(uniq.begin(), uniq.end(), edge_key[k]) - uniq.begin());
        idx_map[k] = mapping[u];
        counts[k] = uniq_count[u];
    }
    // Linear zero crossing of each surface edge: (x0 s1 - x1 s0) / (s1 - s0).
    std::vector<float> crossing(surf_edges.size() * 3);
    for (std::size_t e = 0; e < surf_edges.size(); ++e) {
        const std::uint32_t a = surf_edges[e][0], b = surf_edges[e][1];
        const float w0 = scalar[b], w1 = -scalar[a];
        const float den = w0 + w1;
        for (int d = 0; d < 3; ++d)
            crossing[e * 3 + static_cast<std::size_t>(d)] =
                (vertices[static_cast<std::size_t>(a) * 3 + static_cast<std::size_t>(d)] * w0 +
                 vertices[static_cast<std::size_t>(b) * 3 + static_cast<std::size_t>(d)] * w1) / den;
    }

    // 4. Dual vertices, grouped by the number a cube emits (ascending), cube order inside.
    std::vector<int> nums;
    for (std::size_t i = 0; i < ns; ++i) nums.push_back(kNumVdTable[case_id[i]]);
    std::vector<int> distinct = nums;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<std::int64_t> vd_idx_map(ne, 0);
    std::vector<double> vd_sum;
    std::vector<int> vd_count;
    for (int num : distinct) {
        for (std::size_t i = 0; i < ns; ++i) {
            if (nums[i] != num) continue;
            for (int g = 0; g < num; ++g) {
                const std::size_t vd = vd_count.size();
                vd_sum.resize((vd + 1) * 3, 0.0);
                vd_count.push_back(0);
                for (int j = 0; j < 7; ++j) {
                    const int e = kDmcTable[case_id[i]][g][j];
                    if (e < 0) continue;
                    const std::int32_t se = idx_map[i * 12 + static_cast<std::size_t>(e)];
                    if (se >= 0)
                        for (int d = 0; d < 3; ++d)
                            vd_sum[vd * 3 + static_cast<std::size_t>(d)] += crossing[static_cast<std::size_t>(se) * 3 + static_cast<std::size_t>(d)];
                    ++vd_count[vd];
                    vd_idx_map[i * 12 + static_cast<std::size_t>(e)] = static_cast<std::int64_t>(vd);
                }
            }
        }
    }
    mesh.vertices.resize(vd_count.size());
    for (std::size_t v = 0; v < vd_count.size(); ++v) {
        const double c = vd_count[v] > 0 ? vd_count[v] : 1;
        mesh.vertices[v] = MeshVertex{static_cast<float>(vd_sum[v * 3] / c), static_cast<float>(vd_sum[v * 3 + 1] / c),
                                      static_cast<float>(vd_sum[v * 3 + 2] / c)};
    }

    // 5. Quads around surface edges shared by four surface cubes (stable by edge id).
    std::vector<std::pair<std::int32_t, std::int64_t>> group;   // (surface edge, dual vertex)
    for (std::size_t k = 0; k < ne; ++k)
        if (counts[k] == 4 && idx_map[k] >= 0) group.emplace_back(idx_map[k], vd_idx_map[k]);
    std::stable_sort(group.begin(), group.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::array<std::uint32_t, 4>> flip, keep;
    for (std::size_t q = 0; q + 4 <= group.size(); q += 4) {
        const std::array<std::uint32_t, 4> quad = {static_cast<std::uint32_t>(group[q].second),
                                                   static_cast<std::uint32_t>(group[q + 1].second),
                                                   static_cast<std::uint32_t>(group[q + 2].second),
                                                   static_cast<std::uint32_t>(group[q + 3].second)};
        const auto& edge = surf_edges[static_cast<std::size_t>(group[q].first)];
        if (scalar[edge[0]] > 0.f) flip.push_back({quad[0], quad[1], quad[3], quad[2]});
        else keep.push_back({quad[2], quad[3], quad[1], quad[0]});
    }
    mesh.faces.reserve(2 * (flip.size() + keep.size()));
    for (const auto* list : {&flip, &keep})
        for (const auto& q : *list) {
            mesh.faces.push_back({q[0], q[1], q[3]});
            mesh.faces.push_back({q[3], q[1], q[2]});
        }
    return mesh;
}

Mesh point_to_mesh(const DecodedPoints& p, ExtractStats* stats) {
    const std::size_t n = p.coords.size();
    const int res = p.resolution;
    // Cubes in lexicographic order.
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](std::size_t i) {
        const Coord& c = p.coords[i];
        return (static_cast<std::int64_t>(c.x) * res + c.y) * res + c.z;
    };
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return key(a) < key(b); });
    // Unique cube corners in lexicographic order.
    const std::int64_t side = res + 1;
    std::vector<std::int64_t> corner_key(n * 8);
    for (std::size_t r = 0; r < n; ++r) {
        const Coord& c = p.coords[order[r]];
        for (int k = 0; k < 8; ++k)
            corner_key[r * 8 + static_cast<std::size_t>(k)] =
                (static_cast<std::int64_t>(c.x + kCubeCorners[k][0]) * side + c.y + kCubeCorners[k][1]) * side + c.z +
                kCubeCorners[k][2];
    }
    std::vector<std::int64_t> verts = corner_key;
    std::sort(verts.begin(), verts.end());
    verts.erase(std::unique(verts.begin(), verts.end()), verts.end());
    const std::size_t nv = verts.size();
    std::vector<std::array<std::int32_t, 8>> cubes(n);
    std::vector<Coord> cube_coords(n);
    // Per-vertex means of [sigmoid(sign), sdf, deform x 0.5 (3)].
    std::vector<double> acc(nv * 5, 0.0);
    std::vector<int> cnt(nv, 0);
    for (std::size_t r = 0; r < n; ++r) {
        const std::size_t i = order[r];
        cube_coords[r] = p.coords[i];
        const float* f = p.feat.data() + i * 32;
        const float* s = p.sign.data() + i * 8;
        for (int k = 0; k < 8; ++k) {
            const std::size_t v = static_cast<std::size_t>(
                std::lower_bound(verts.begin(), verts.end(), corner_key[r * 8 + static_cast<std::size_t>(k)]) - verts.begin());
            cubes[r][static_cast<std::size_t>(k)] = static_cast<std::int32_t>(v);
            double* a = acc.data() + v * 5;
            a[0] += 1.0 / (1.0 + std::exp(-static_cast<double>(s[k])));
            a[1] += f[k];
            for (int d = 0; d < 3; ++d) a[2 + d] += 0.5 * f[8 + 3 * k + d];
            ++cnt[v];
        }
    }
    std::vector<float> positions(nv * 3), sdf(nv);
    const float* m = p.matrix;
    for (std::size_t v = 0; v < nv; ++v) {
        const double c = cnt[v];
        const std::int64_t kk = verts[v];
        const double g[3] = {static_cast<double>(kk / (side * side)), static_cast<double>((kk / side) % side),
                             static_cast<double>(kk % side)};
        double q[3];
        for (int d = 0; d < 3; ++d) q[d] = g[d] + acc[v * 5 + 2 + static_cast<std::size_t>(d)] / c;
        for (int r = 0; r < 3; ++r)
            positions[v * 3 + static_cast<std::size_t>(r)] =
                static_cast<float>(m[r * 4] * q[0] + m[r * 4 + 1] * q[1] + m[r * 4 + 2] * q[2] + m[r * 4 + 3]);
        const double sign = acc[v * 5] / c;
        const float mag = static_cast<float>(std::fabs(acc[v * 5 + 1] / c));
        sdf[v] = sign >= 0.5 ? mag : -mag;
    }
    Mesh mesh = flexicubes(positions, sdf, cubes, cube_coords, res);
    if (stats) {
        stats->cubes = n;
        stats->cube_vertices = nv;
        stats->surface_faces = mesh.faces.size();
    }
    return mesh;
}

namespace {

// One boundary loop by ear clipping (fill_hole._ear_clip), float32 like the numpy original.
void ear_clip(const Mesh& mesh, std::vector<std::uint32_t> idx, std::vector<std::array<std::uint32_t, 3>>* out) {
    struct V3 {
        float x, y, z;
    };
    auto sub = [](V3 a, V3 b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; };
    auto cross = [](V3 a, V3 b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; };
    auto dot = [](V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    std::vector<V3> pts(idx.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const MeshVertex& v = mesh.vertices[idx[i]];
        pts[i] = V3{v.x, v.y, v.z};
    }
    std::vector<V3> T, N;
    while (true) {
        const std::size_t n = idx.size();
        if (n == 3) {
            out->push_back({idx[2], idx[1], idx[0]});
            break;
        }
        T.resize(n);
        V3 center{0, 0, 0};
        for (std::size_t i = 0; i < n; ++i) {
            const V3 t = sub(pts[(i + 1) % n], pts[i]);
            const float len = std::sqrt(dot(t, t)) + 1e-6f;
            T[i] = V3{t.x / len, t.y / len, t.z / len};
            center.x += pts[i].x;
            center.y += pts[i].y;
            center.z += pts[i].z;
        }
        center = V3{center.x / static_cast<float>(n), center.y / static_cast<float>(n), center.z / static_cast<float>(n)};
        std::size_t ear = 0;
        double best = -INFINITY;
        for (std::size_t i = 0; i < n; ++i) {
            const V3 tp = T[(i + n - 1) % n];
            const V3 nrm = cross(V3{-tp.x, -tp.y, -tp.z}, T[i]);
            const V3 P = sub(pts[(i + 1) % n], center), Q = sub(pts[i], center);
            const float s = dot(cross(P, Q), nrm);
            const float sign = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
            const float sin_v = std::sqrt(dot(nrm, nrm)) * sign;
            const float cos_v = -dot(tp, T[i]);
            const float A = std::atan2(sin_v, cos_v);
            const double score = A == 0.f ? INFINITY : 1.0 / static_cast<double>(A);
            if (score > best) {
                best = score;
                ear = i;
            }
        }
        const std::size_t i0 = (ear + 1) % n, i2 = (ear + n - 1) % n;
        out->push_back({idx[i0], idx[ear], idx[i2]});
        idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(ear));
        pts.erase(pts.begin() + static_cast<std::ptrdiff_t>(ear));
    }
}

}  // namespace

HoleStats fill_mesh_holes(Mesh* mesh, std::size_t max_loop) {
    HoleStats st;
    const std::size_t nf = mesh->faces.size();
    // Directed half-edges in the original's order: all (v0, v1), then (v1, v2), then (v2, v0).
    std::vector<std::array<std::uint32_t, 2>> directed(3 * nf);
    for (std::size_t f = 0; f < nf; ++f) {
        const auto& t = mesh->faces[f];
        directed[f] = {t[0], t[1]};
        directed[nf + f] = {t[1], t[2]};
        directed[2 * nf + f] = {t[2], t[0]};
    }
    std::unordered_map<std::uint64_t, std::uint32_t> count;
    count.reserve(directed.size());
    auto ukey = [](const std::array<std::uint32_t, 2>& e) {
        const std::uint64_t a = std::min(e[0], e[1]), b = std::max(e[0], e[1]);
        return (a << 32) | b;
    };
    for (const auto& e : directed) ++count[ukey(e)];
    std::vector<std::array<std::uint32_t, 2>> boundary;
    for (const auto& e : directed)
        if (count[ukey(e)] == 1) boundary.push_back(e);
    std::unordered_map<std::uint32_t, std::vector<std::size_t>> outgoing;
    for (std::size_t i = 0; i < boundary.size(); ++i) outgoing[boundary[i][0]].push_back(i);
    std::vector<char> visited(boundary.size(), 0);
    std::vector<std::array<std::uint32_t, 3>> added;
    for (std::size_t i = 0; i < boundary.size(); ++i) {
        if (visited[i]) continue;
        visited[i] = 1;
        const std::uint32_t start = boundary[i][0];
        std::vector<std::uint32_t> loop = {start, boundary[i][1]};
        while (loop.back() != start) {
            bool advanced = false;
            auto it = outgoing.find(loop.back());
            if (it != outgoing.end())
                for (std::size_t next : it->second)
                    if (!visited[next]) {
                        visited[next] = 1;
                        loop.push_back(boundary[next][1]);
                        advanced = true;
                        break;
                    }
            if (!advanced) break;
        }
        if (loop.front() == loop.back() && loop.size() > 3) {
            loop.pop_back();
            ++st.loops;
            if (loop.size() >= 3 && loop.size() <= max_loop) {
                ear_clip(*mesh, loop, &added);
                ++st.filled;
            }
        }
    }
    st.added_faces = added.size();
    mesh->faces.insert(mesh->faces.end(), added.begin(), added.end());
    return st;
}

}  // namespace gufo::hi3d
