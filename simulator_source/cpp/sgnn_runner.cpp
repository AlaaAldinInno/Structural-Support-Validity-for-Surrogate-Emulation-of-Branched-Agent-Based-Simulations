#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

constexpr int EMPTY = -1;

using Vec = std::vector<double>;
using RGB = std::array<int, 3>;

std::string trim_float(double value, int precision = 2) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    std::string text = out.str();
    while (!text.empty() && text.back() == '0') text.pop_back();
    if (!text.empty() && text.back() == '.') text.pop_back();
    return text.empty() ? "0" : text;
}

std::string social_mode_tag(const std::string& mode) {
    if (mode == "none") return "sgnone";
    if (mode == "random") return "sgrand";
    if (mode == "small_world") return "sgsw";
    return "sg" + mode;
}

std::string short_social_mode_tag(const std::string& mode) {
    if (mode == "none") return "n";
    if (mode == "random") return "r";
    if (mode == "small_world") return "sw";
    return mode;
}

struct SimConfig {
    int size = 40;
    double empty_fraction = 0.22;
    int emb_dim = 45;
    double tau = 0.0;
    double epsilon = 0.03;
    double lam = 0.06;
    int steps = 16;
    int gcn_layers = 2;
    int seed = 42;
    std::string variant = "with_influencer";
    std::string similarity = "hybrid";
    bool adaptive_tau = true;
    double tau_quantile = 0.35;

    std::string social_graph_mode = "none";
    int social_k = 4;
    double social_rewire_prob = 0.15;
    double social_weight = 0.0;
    double residential_weight = 1.0;
    double influencer_weight = 1.0;
    bool rebuild_social_graph_each_step = false;

    bool use_economic_constraint = false;
    std::string wealth_mode = "normal";
    double wealth_mean = 1.0;
    double wealth_std = 0.25;
    std::string neighborhood_cost_mode = "local_mean_wealth";
    double affordability_margin = 0.0;
    std::string baseline_move_policy = "legacy_fallback_random";
    std::string empty_neighbor_satisfaction_mode = "perfect";
    std::string empty_target_acceptability_mode = "perfect";
    std::string study_scope = "legacy";
    std::string seed_set = "legacy7";
    bool record_frames = true;
    std::string stop_policy = "fixed";
    int convergence_window = 10;
    int convergence_min_steps = 20;
    double convergence_move_rate_threshold = -1.0;
    double convergence_blocked_rate_range_threshold = -1.0;
    double convergence_entropy_range_threshold = -1.0;
    double convergence_drift_range_threshold = -1.0;
    double convergence_jammed_blocked_rate_threshold = 0.8;

    bool log_decisions = false;
    std::string decision_log_dir = "outputs_ai/decision_logs/structural";
    int candidate_sample_size = 32;
    std::string decision_log_run_tag;
    std::string decision_log_condition;
    std::string decision_log_experiment_family = "affordability_constrained_relocation";

    bool log_pre_decision_snapshots = false;
    std::string snapshot_log_dir = "outputs_ai/diagnostics/structural_snapshot_equivalence/snapshots";
    int snapshot_max_steps = -1;
    int snapshot_max_decisions = -1;
    std::string snapshot_format = "csv";
    bool snapshot_stop_after_limit = false;
};

bool is_core_structural_condition(const SimConfig& cfg);
std::string structural_core_condition(const SimConfig& cfg);
std::string structural_condition_display(const SimConfig& cfg);
std::string structural_condition_id(const SimConfig& cfg);

struct StepMetrics {
    int step{};
    int moves{};
    int dissatisfied_agents{};
    int blocked_moves{};
    double blocked_move_rate{};
    double tau{};
    double entropy{};
    double gini{};
    double drift{};
    int occupied_agents{};
    double move_rate{};
    double blocked_moves_per_occupied{};
    int improving_unconstrained_agents{};
    int improving_feasible_agents{};
    int affordability_blocked_agents{};
    double affordability_blocked_share{};
};

struct ClusterStats {
    int total_clusters = 0;
    std::array<int, 3> num_clusters{0, 0, 0};
    std::array<int, 3> largest_cluster{0, 0, 0};
    std::array<int, 3> total_cells{0, 0, 0};
    std::array<double, 3> largest_cluster_fraction{0.0, 0.0, 0.0};
    std::array<std::vector<int>, 3> cluster_sizes;
};

struct FinalMetrics {
    double mean_local_wealth_variance = 0.0;
    double same_type_wealth_corr = 0.0;
    double wealth_moran_like = 0.0;
    double blocked_move_burden = 0.0;
    double mean_social_degree = 0.0;
    int num_social_edges = 0;
    int stopping_step = 0;
    int max_steps = 0;
    int converged_flag = 0;
    int first_convergence_step = 0;
    int recent_window_used = 0;
    double recent_move_rate_mean = 0.0;
    double recent_move_rate_max = 0.0;
    double recent_blocked_move_rate_mean = 0.0;
    double recent_blocked_move_rate_range = 0.0;
    double recent_entropy_range = 0.0;
    double recent_entropy_delta = 0.0;
    double recent_drift_range = 0.0;
    std::string stop_reason = "fixed_horizon";
};

struct PropagationSources {
    std::vector<int> residential_sites;
    std::vector<int> social_sites;
    std::vector<int> influencer_nodes;
};

struct FinalRow {
    SimConfig cfg;
    StepMetrics m;
    ClusterStats clusters;
    FinalMetrics final_metrics;
    std::string run_tag;
};

struct JobGridResult {
    std::vector<FinalRow> rows;
    std::size_t executed = 0;
    std::size_t skipped_existing = 0;
};

struct RecentWindowSummary {
    int window_used = 0;
    double move_rate_mean = 0.0;
    double move_rate_max = 0.0;
    double blocked_move_rate_mean = 0.0;
    double blocked_move_rate_range = 0.0;
    double entropy_range = 0.0;
    double entropy_delta = 0.0;
    double drift_range = 0.0;
};

struct ConvergenceStatus {
    bool reached = false;
    std::string reason;
};

struct FrameSnapshot {
    int step = 0;
    std::vector<RGB> frame;
};

struct PaperSimulator {
    SimConfig cfg;
    int n;
    std::mt19937 gen;
    std::normal_distribution<double> n01{0.0, 1.0};
    std::vector<std::vector<int>> neigh;
    std::vector<std::vector<int>> social_graph;
    std::vector<Vec> x;
    std::vector<int> labels;
    std::vector<bool> empty;
    std::unordered_map<int, int> infl_link;
    std::vector<int> agent_id;
    std::vector<double> wealth;
    std::array<int, 3> influencers;
    std::vector<Vec> centers;
    std::vector<Vec> species_proto;
    double global_mean_agent_wealth = 0.0;

    struct CandidateInfo {
        int target = EMPTY;
        double score = 0.0;
        double same_type_ratio = 0.0;
        double latent_similarity = 0.0;
        bool acceptable = false;
        bool improving = false;
        bool affordable = true;
        double local_wealth_mean = 0.0;
        double affordability_gap = 0.0;
        int neighbor_count = 0;
        double same_group_neighbor_share = 0.0;
        double entropy = 0.0;
        double gini = 0.0;
        double vacancy_context = 0.0;
        double distance_from_current = 0.0;
    };

    explicit PaperSimulator(const SimConfig& c)
        : cfg(c), n(cfg.size * cfg.size), gen(cfg.seed), influencers{n, n + 1, n + 2} {
        validate_config();
        neigh = build_neighbors();
        social_graph.assign(n, {});
        x.assign(n + 3, Vec(cfg.emb_dim, 0.0));
        labels.resize(n);
        empty.resize(n);
        agent_id.resize(n);
        wealth.assign(n, 0.0);

        std::uniform_int_distribution<int> sp(0, 2);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int i = 0; i < n; ++i) {
            labels[i] = sp(gen);
            empty[i] = u01(gen) < cfg.empty_fraction;
            agent_id[i] = empty[i] ? EMPTY : i;
        }

        centers = build_centers();
        species_proto = species_prototypes();
        init_state();
        global_mean_agent_wealth = compute_global_mean_wealth();
        social_graph = build_social_graph();
    }

    void validate_config() const {
        if (cfg.social_graph_mode == "homophily_biased") {
            throw std::runtime_error("social_graph_mode=homophily_biased is intentionally deferred in v1.");
        }
        if (cfg.social_graph_mode != "none" && cfg.social_graph_mode != "random" && cfg.social_graph_mode != "small_world") {
            throw std::runtime_error("Unsupported social_graph_mode: " + cfg.social_graph_mode);
        }
        if (cfg.wealth_mode != "normal") {
            throw std::runtime_error("Unsupported wealth_mode: " + cfg.wealth_mode);
        }
        if (cfg.neighborhood_cost_mode != "local_mean_wealth") {
            throw std::runtime_error("Unsupported neighborhood_cost_mode: " + cfg.neighborhood_cost_mode);
        }
        if (cfg.stop_policy != "fixed" && cfg.stop_policy != "convergence") {
            throw std::runtime_error("Unsupported stop_policy: " + cfg.stop_policy);
        }
        if (cfg.baseline_move_policy != "legacy_fallback_random" &&
            cfg.baseline_move_policy != "strict_acceptable_only") {
            throw std::runtime_error("Unsupported baseline_move_policy: " + cfg.baseline_move_policy);
        }
        if (cfg.snapshot_format != "csv") {
            throw std::runtime_error("Unsupported snapshot_format: " + cfg.snapshot_format);
        }
        const auto empty_mode_ok = [](const std::string& mode) {
            return mode == "perfect" || mode == "neutral" || mode == "zero";
        };
        if (!empty_mode_ok(cfg.empty_neighbor_satisfaction_mode)) {
            throw std::runtime_error("Unsupported empty_neighbor_satisfaction_mode: " +
                                     cfg.empty_neighbor_satisfaction_mode);
        }
        if (!empty_mode_ok(cfg.empty_target_acceptability_mode)) {
            throw std::runtime_error("Unsupported empty_target_acceptability_mode: " +
                                     cfg.empty_target_acceptability_mode);
        }
        if (cfg.steps <= 0) {
            throw std::runtime_error("steps must be positive.");
        }
        if (cfg.stop_policy == "convergence") {
            if (cfg.convergence_window <= 0) {
                throw std::runtime_error("convergence_window must be positive when stop_policy=convergence.");
            }
            if (cfg.convergence_move_rate_threshold < 0.0) {
                throw std::runtime_error("convergence_move_rate_threshold must be non-negative when stop_policy=convergence.");
            }
        }
    }

    double gauss(double mean, double stddev) { return mean + stddev * n01(gen); }

    double norm(const Vec& v) const {
        double s = 0.0;
        for (double d : v) s += d * d;
        return std::sqrt(s);
    }

    Vec normalize(Vec v) const {
        double z = norm(v);
        if (z <= 1e-12) return v;
        for (double& d : v) d /= z;
        return v;
    }

    double empty_neighbor_value(const std::string& mode) const {
        if (mode == "perfect") return 1.0;
        if (mode == "neutral") return 0.5;
        return 0.0;
    }

    double cos(const Vec& a, const Vec& b) const {
        double na = norm(a), nb = norm(b);
        if (na <= 1e-12 || nb <= 1e-12) return 0.0;
        double d = 0.0;
        for (size_t i = 0; i < a.size(); ++i) d += a[i] * b[i];
        return d / (na * nb);
    }

    double neg_l2(const Vec& a, const Vec& b) const {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double t = a[i] - b[i];
            s += t * t;
        }
        return -std::sqrt(s);
    }

    double sim(const Vec& a, const Vec& b) const {
        if (cfg.similarity == "cosine") return cos(a, b);
        if (cfg.similarity == "neg_l2") return neg_l2(a, b);
        return 0.75 * cos(a, b) + 0.25 * (neg_l2(a, b) / 6.0);
    }

    std::vector<std::vector<int>> build_neighbors() const {
        std::vector<std::vector<int>> out(n + 3);
        for (int r = 0; r < cfg.size; ++r) {
            for (int c = 0; c < cfg.size; ++c) {
                const int u = r * cfg.size + c;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (!dr && !dc) continue;
                        const int rr = r + dr;
                        const int cc = c + dc;
                        if (rr >= 0 && rr < cfg.size && cc >= 0 && cc < cfg.size) out[u].push_back(rr * cfg.size + cc);
                    }
                }
            }
        }
        return out;
    }

    std::vector<Vec> build_centers() {
        std::vector<Vec> cts;
        for (int k = 0; k < 45; ++k) {
            const int g = k / 15;
            Vec c(cfg.emb_dim, 0.0);
            for (int i = 0; i < cfg.emb_dim; ++i) c[i] = gauss(-1.6, 0.2);
            const int start = g * 15;
            const int end = std::min((g + 1) * 15, cfg.emb_dim);
            for (int i = start; i < end; ++i) c[i] = gauss(3.6, 0.35);
            cts.push_back(normalize(c));
        }
        return cts;
    }

    std::vector<Vec> species_prototypes() const {
        std::vector<Vec> p(3, Vec(cfg.emb_dim, 0.0));
        for (int g = 0; g < 3; ++g) {
            for (int j = 0; j < 15; ++j) {
                for (int i = 0; i < cfg.emb_dim; ++i) p[g][i] += centers[g * 15 + j][i] / 15.0;
            }
            p[g] = normalize(p[g]);
        }
        return p;
    }

    Vec sample_species_vector(int g) {
        std::uniform_int_distribution<int> pick(0, 14);
        const Vec& c = centers[g * 15 + pick(gen)];
        Vec v(cfg.emb_dim, 0.0);
        for (int i = 0; i < cfg.emb_dim; ++i) v[i] = gauss(c[i], 0.2);
        return normalize(v);
    }

    double sample_wealth() {
        return std::max(0.0, gauss(cfg.wealth_mean, cfg.wealth_std));
    }

    void init_state() {
        for (int i = 0; i < n; ++i) {
            if (empty[i]) {
                x[i] = Vec(cfg.emb_dim, 0.0);
                agent_id[i] = EMPTY;
                continue;
            }
            x[i] = sample_species_vector(labels[i]);
            wealth[i] = sample_wealth();
        }
        for (int g = 0; g < 3; ++g) x[influencers[g]] = species_proto[g];
        if (cfg.variant == "with_influencer") {
            for (int i = 0; i < n; ++i) {
                if (!empty[i]) infl_link[i] = influencers[labels[i]];
            }
        }
    }

    std::vector<int> current_agent_ids() const {
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (!empty[i] && agent_id[i] != EMPTY) ids.push_back(agent_id[i]);
        }
        return ids;
    }

    static std::uint64_t edge_key(int a, int b) {
        const std::uint32_t lo = static_cast<std::uint32_t>(std::min(a, b));
        const std::uint32_t hi = static_cast<std::uint32_t>(std::max(a, b));
        return (static_cast<std::uint64_t>(lo) << 32U) | hi;
    }

    static void add_edge(int a, int b, std::vector<std::vector<int>>& graph, std::unordered_set<std::uint64_t>& seen) {
        if (a == b || a == EMPTY || b == EMPTY) return;
        const auto key = edge_key(a, b);
        if (!seen.insert(key).second) return;
        graph[a].push_back(b);
        graph[b].push_back(a);
    }

    std::vector<std::vector<int>> build_social_graph() {
        std::vector<std::vector<int>> graph(n);
        if (cfg.social_graph_mode == "none" || cfg.social_weight <= 0.0 || cfg.social_k <= 0) return graph;

        std::vector<int> active_agents = current_agent_ids();
        if (active_agents.size() < 2) return graph;

        std::unordered_set<std::uint64_t> seen;
        seen.reserve(active_agents.size() * static_cast<size_t>(std::max(1, cfg.social_k)));

        if (cfg.social_graph_mode == "random") {
            const int max_degree = std::min<int>(cfg.social_k, static_cast<int>(active_agents.size() - 1));
            std::uniform_int_distribution<int> pick(0, static_cast<int>(active_agents.size()) - 1);
            for (int agent : active_agents) {
                int attempts = 0;
                const int max_attempts = std::max(20, max_degree * 20);
                while (static_cast<int>(graph[agent].size()) < max_degree && attempts < max_attempts) {
                    ++attempts;
                    const int other = active_agents[pick(gen)];
                    add_edge(agent, other, graph, seen);
                }
            }
            return graph;
        }

        std::shuffle(active_agents.begin(), active_agents.end(), gen);
        const int count = static_cast<int>(active_agents.size());
        const int half_window = std::max(1, std::min(cfg.social_k, count - 1) / 2);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_int_distribution<int> pick(0, count - 1);

        for (int idx = 0; idx < count; ++idx) {
            const int agent = active_agents[idx];
            for (int offset = 1; offset <= half_window; ++offset) {
                int other = active_agents[(idx + offset) % count];
                if (u01(gen) < cfg.social_rewire_prob) {
                    int attempts = 0;
                    const int max_attempts = std::max(20, cfg.social_k * 20);
                    while (attempts < max_attempts) {
                        ++attempts;
                        const int candidate = active_agents[pick(gen)];
                        if (candidate == agent) continue;
                        if (seen.find(edge_key(agent, candidate)) != seen.end()) continue;
                        other = candidate;
                        break;
                    }
                }
                add_edge(agent, other, graph, seen);
            }
        }
        return graph;
    }

    std::vector<int> build_site_by_agent() const {
        std::vector<int> site_by_agent(n, EMPTY);
        for (int i = 0; i < n; ++i) {
            if (!empty[i] && agent_id[i] != EMPTY) site_by_agent[agent_id[i]] = i;
        }
        return site_by_agent;
    }

    double site_wealth(int site) const {
        if (site < 0 || site >= n || empty[site] || agent_id[site] == EMPTY) return 0.0;
        return wealth[agent_id[site]];
    }

    double compute_global_mean_wealth() const {
        double total = 0.0;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            if (empty[i] || agent_id[i] == EMPTY) continue;
            total += wealth[agent_id[i]];
            ++count;
        }
        return count ? total / static_cast<double>(count) : 0.0;
    }

    int social_edge_count() const {
        std::size_t total_degree = 0;
        for (const auto& nbrs : social_graph) total_degree += nbrs.size();
        return static_cast<int>(total_degree / 2);
    }

    double mean_social_degree() const {
        const auto active_agents = current_agent_ids();
        if (active_agents.empty()) return 0.0;
        double total_degree = 0.0;
        for (int agent : active_agents) total_degree += static_cast<double>(social_graph[agent].size());
        return total_degree / static_cast<double>(active_agents.size());
    }

    std::vector<int> occupied_residential_neighbors(int site, int exclude_site = EMPTY) const {
        std::vector<int> out;
        if (site >= n || (site < n && empty[site])) return out;
        for (int other : neigh[site]) {
            if (other == exclude_site || other >= n || empty[other]) continue;
            out.push_back(other);
        }
        return out;
    }

    PropagationSources propagation_sources_for_site(int site, const std::vector<int>& site_by_agent) const {
        PropagationSources src;
        if (site >= n || empty[site]) return src;

        src.residential_sites = occupied_residential_neighbors(site);
        if (cfg.social_graph_mode != "none" && cfg.social_weight > 0.0) {
            const int stable_agent = agent_id[site];
            if (stable_agent != EMPTY) {
                for (int other_agent : social_graph[stable_agent]) {
                    if (other_agent < 0 || other_agent >= n) continue;
                    const int social_site = site_by_agent[other_agent];
                    if (social_site == EMPTY || social_site == site || empty[social_site]) continue;
                    src.social_sites.push_back(social_site);
                }
            }
        }
        if (cfg.variant == "with_influencer") {
            auto it = infl_link.find(site);
            if (it != infl_link.end()) src.influencer_nodes.push_back(it->second);
        }
        return src;
    }

    std::vector<int> compatibility_neighbors_for_site(int site) const {
        std::vector<int> out = occupied_residential_neighbors(site);
        if (cfg.variant == "with_influencer") {
            auto it = infl_link.find(site);
            if (it != infl_link.end()) out.push_back(it->second);
        }
        return out;
    }

    std::vector<int> relocation_context_for_target(int moving_site, int target) const {
        std::vector<int> out;
        for (int other : neigh[target]) {
            if (other >= n || empty[other] || other == moving_site) continue;
            out.push_back(other);
        }
        if (cfg.variant == "with_influencer") {
            auto it = infl_link.find(moving_site);
            if (it != infl_link.end()) out.push_back(it->second);
        }
        return out;
    }

    bool weighted_source_mean(const std::vector<Vec>& emb, const PropagationSources& src, Vec& out) const {
        out.assign(cfg.emb_dim, 0.0);
        double total_weight = 0.0;

        auto add_group = [&](const std::vector<int>& nodes, double weight) {
            if (nodes.empty() || weight <= 0.0) return;
            Vec mean(cfg.emb_dim, 0.0);
            for (int idx : nodes) {
                for (int k = 0; k < cfg.emb_dim; ++k) mean[k] += emb[idx][k];
            }
            const double inv = 1.0 / static_cast<double>(nodes.size());
            for (int k = 0; k < cfg.emb_dim; ++k) out[k] += weight * mean[k] * inv;
            total_weight += weight;
        };

        add_group(src.residential_sites, cfg.residential_weight);
        add_group(src.social_sites, cfg.social_weight);
        add_group(src.influencer_nodes, cfg.influencer_weight);

        if (total_weight <= 0.0) return false;
        for (int k = 0; k < cfg.emb_dim; ++k) out[k] /= total_weight;
        return true;
    }

    std::vector<Vec> propagate() const {
        const auto site_by_agent = build_site_by_agent();
        std::vector<Vec> h = x;
        for (int layer = 0; layer < cfg.gcn_layers; ++layer) {
            std::vector<Vec> next_h = h;
            for (int i = 0; i < n; ++i) {
                if (empty[i]) continue;
                const auto src = propagation_sources_for_site(i, site_by_agent);
                Vec agg;
                if (!weighted_source_mean(h, src, agg)) continue;
                for (int k = 0; k < cfg.emb_dim; ++k) next_h[i][k] = 0.5 * h[i][k] + 0.5 * agg[k];
                next_h[i] = normalize(next_h[i]);
            }
            h.swap(next_h);
        }
        return h;
    }

    double same_type_ratio(int site) const {
        const auto nbs = occupied_residential_neighbors(site);
        if (nbs.empty()) return empty_neighbor_value(cfg.empty_neighbor_satisfaction_mode);
        int same = 0;
        for (int other : nbs) {
            if (labels[other] == labels[site]) ++same;
        }
        return static_cast<double>(same) / static_cast<double>(nbs.size());
    }

    double same_type_ratio_if_moved(int site, int target) const {
        std::vector<int> nbs;
        for (int other : neigh[target]) {
            if (other >= n || empty[other] || other == site) continue;
            nbs.push_back(other);
        }
        if (nbs.empty()) return empty_neighbor_value(cfg.empty_target_acceptability_mode);
        int same = 0;
        for (int other : nbs) {
            if (labels[other] == labels[site]) ++same;
        }
        return static_cast<double>(same) / static_cast<double>(nbs.size());
    }

    std::vector<RGB> render_frame(const std::vector<Vec>& emb) const {
        std::vector<RGB> frame(n);
        for (int i = 0; i < n; ++i) {
            if (empty[i]) {
                frame[i] = {245, 245, 245};
            } else {
                const auto w = color_weights(emb[i]);
                frame[i] = {
                    static_cast<int>(w[0] * 235 + w[1] * 70 + w[2] * 70),
                    static_cast<int>(w[0] * 70 + w[1] * 215 + w[2] * 110),
                    static_cast<int>(w[0] * 70 + w[1] * 90 + w[2] * 235),
                };
            }
        }
        return frame;
    }

    double adaptive_tau(std::vector<double> sat) const {
        if (sat.empty() || !cfg.adaptive_tau) return cfg.tau;
        std::sort(sat.begin(), sat.end());
        const int q = std::clamp(static_cast<int>(cfg.tau_quantile * static_cast<double>(sat.size() - 1)), 0,
                                 static_cast<int>(sat.size() - 1));
        return sat[q];
    }

    double latent_satisfaction(int site, const std::vector<Vec>& emb) const {
        const auto nbs = compatibility_neighbors_for_site(site);
        if (nbs.empty()) return 0.0;
        double total = 0.0;
        for (int other : nbs) total += sim(emb[site], emb[other]);
        return total / static_cast<double>(nbs.size());
    }

    double relocation_score(int site, int target, const std::vector<Vec>& emb) const {
        const auto nbs = relocation_context_for_target(site, target);
        if (nbs.empty()) return 0.0;
        double total = 0.0;
        for (int other : nbs) total += sim(emb[site], emb[other]);
        return total / static_cast<double>(nbs.size());
    }

    std::pair<bool, double> local_mean_wealth_around(int site, int exclude_site = EMPTY) const {
        double total = 0.0;
        int count = 0;
        for (int other : neigh[site]) {
            if (other >= n || empty[other] || other == exclude_site) continue;
            total += site_wealth(other);
            ++count;
        }
        if (!count) return {false, global_mean_agent_wealth};
        return {true, total / static_cast<double>(count)};
    }

    bool is_move_affordable(int site, int target) const {
        if (!cfg.use_economic_constraint) return true;
        const double agent_wealth = site_wealth(site);
        const auto [has_local_context, local_cost] = local_mean_wealth_around(target, site);
        const double threshold = has_local_context ? local_cost : global_mean_agent_wealth;
        return agent_wealth + cfg.affordability_margin >= threshold;
    }

    double affordability_threshold_for(int site, int target) const {
        const auto [has_local_context, local_cost] = local_mean_wealth_around(target, site);
        return has_local_context ? local_cost : global_mean_agent_wealth;
    }

    std::string run_tag() const {
        if (!cfg.decision_log_run_tag.empty()) return cfg.decision_log_run_tag;
        std::ostringstream out;
        out << cfg.variant << "_size" << cfg.size << "_seed" << cfg.seed << "_L" << cfg.gcn_layers
            << "_" << cfg.similarity << (cfg.use_economic_constraint ? "_econ" : "_noecon");
        return out.str();
    }

    std::string condition_name() const {
        if (!cfg.decision_log_condition.empty()) return cfg.decision_log_condition;
        return cfg.variant + (cfg.use_economic_constraint ? " + economic_constraint" : " + no_economic_constraint");
    }

    std::string num(double value) const {
        if (!std::isfinite(value)) return "";
        std::ostringstream out;
        out << std::fixed << std::setprecision(6) << value;
        return out.str();
    }

    std::string snapshot_num(double value) const {
        if (!std::isfinite(value)) return "";
        std::ostringstream out;
        out << std::fixed << std::setprecision(12) << value;
        return out.str();
    }

    std::string flag(bool value) const { return value ? "1" : "0"; }

    void write_csv_row(std::ofstream& out, const std::vector<std::string>& cols) const {
        for (std::size_t idx = 0; idx < cols.size(); ++idx) {
            if (idx) out << ",";
            const std::string& cell = cols[idx];
            const bool quote = cell.find_first_of(",\"\n\r") != std::string::npos;
            if (!quote) {
                out << cell;
                continue;
            }
            out << "\"";
            for (char ch : cell) {
                if (ch == '"') out << "\"\"";
                else out << ch;
            }
            out << "\"";
        }
        out << "\n";
    }

    void write_decision_header(std::ofstream& out) const {
        write_csv_row(out, {
            "decision_id","paper_id","experiment_family","condition","model_variant","size_L","seed","step","agent_id",
            "current_site","current_row","current_col","group_label","wealth","current_satisfaction","tau_t","dissatisfied",
            "moved","stayed","adapted","relabeled","old_label","new_label","num_vacant_candidates",
            "num_acceptable_candidates","num_affordable_candidates","num_improving_unconstrained_candidates",
            "num_improving_feasible_candidates","unconstrained_best_score","feasible_best_score",
            "unconstrained_best_target","feasible_best_target","chosen_target","affordability_blocked",
            "blocked_move_recorded","blocked_move_rate_denominator_type","affordability_threshold_at_best_unconstrained",
            "affordability_threshold_at_best_feasible","affordability_gap_best_unconstrained","affordability_gap_best_feasible",
            "was_improving_unconstrained","was_improving_feasible","was_preference_feasibility_conflict",
            "propagation_depth","influencer_enabled","social_layer_enabled","anchor_similarity_current",
            "anchor_similarity_target","latent_score_current","latent_score_best_target","adaptation_norm","relabel_cosine_margin"
        });
    }

    void write_candidate_header(std::ofstream& out) const {
        write_csv_row(out, {
            "decision_id","candidate_id","target_site","target_row","target_col","is_chosen","is_unconstrained_best",
            "is_feasible_best","is_affordable","is_acceptable","is_improving","target_score_handcoded",
            "target_same_type_ratio","target_latent_similarity","target_local_wealth_mean","target_affordability_gap",
            "target_neighbor_count","target_same_group_neighbor_share","target_entropy_local","target_gini_local",
            "target_vacancy_context","distance_from_current","candidate_sampling_reason"
        });
    }

    void write_snapshot_decision_header(std::ofstream& out) const {
        write_csv_row(out, {
            "run_tag","decision_id","paper_id","condition","model_variant","size_L","seed","step","agent_id",
            "current_site","current_row","current_col","group_label","wealth","current_satisfaction","tau_t",
            "use_economic_constraint","condition_id","condition_display","core_condition","is_core_condition"
        });
    }

    void write_snapshot_grid_header(std::ofstream& out) const {
        write_csv_row(out, {
            "run_tag","decision_id","site","row","col","occupied","agent_id_at_site","group_label_at_site",
            "wealth_at_site","is_vacant"
        });
    }

    void write_snapshot_candidate_header(std::ofstream& out) const {
        write_csv_row(out, {
            "run_tag","decision_id","candidate_id","target_site","target_row","target_col","is_candidate_sampled",
            "is_chosen","is_affordable","is_acceptable","is_improving","target_same_type_ratio",
            "target_local_wealth_mean","target_affordability_gap","target_neighbor_count",
            "target_same_group_neighbor_share","target_entropy_local","target_gini_local","target_vacancy_context",
            "distance_from_current","current_satisfaction","tau_t","wealth","size_L","step","group_label",
            "current_site","current_row","current_col","num_vacant_candidates","num_affordable_candidates",
            "vacant_candidate_share","affordable_candidate_share","affordable_fraction_of_vacant",
            "target_row_norm","target_col_norm","current_row_norm","current_col_norm","target_site_norm",
            "distance_norm","step_norm_by_cells","target_affordability_gap_norm","wealth_minus_local_wealth_mean",
            "local_wealth_ratio","candidate_sampling_reason"
        });
    }

    double safe_denominator(double value, double fallback = 1.0) const {
        return std::abs(value) > 1e-12 ? value : fallback;
    }

    std::vector<int> target_residential_neighbors(int moving_site, int target) const {
        std::vector<int> out;
        for (int other : neigh[target]) {
            if (other >= n || empty[other] || other == moving_site) continue;
            out.push_back(other);
        }
        return out;
    }

    CandidateInfo make_candidate_info(int site, int target, double current_satisfaction, double tau_t,
                                      const std::vector<Vec>& emb) const {
        CandidateInfo info;
        info.target = target;
        info.same_type_ratio = same_type_ratio_if_moved(site, target);
        info.latent_similarity = relocation_score(site, target, emb);
        info.score = cfg.variant == "baseline" ? info.same_type_ratio : info.latent_similarity;
        info.acceptable = cfg.variant == "baseline" ? info.same_type_ratio >= tau_t
                                                     : info.score > current_satisfaction + cfg.epsilon;
        info.improving = info.acceptable;
        info.affordable = is_move_affordable(site, target);
        info.local_wealth_mean = affordability_threshold_for(site, target);
        info.affordability_gap = site_wealth(site) - info.local_wealth_mean;

        const auto nbs = target_residential_neighbors(site, target);
        info.neighbor_count = static_cast<int>(nbs.size());
        std::array<int, 3> counts{0, 0, 0};
        for (int other : nbs) {
            if (labels[other] >= 0 && labels[other] < 3) counts[labels[other]] += 1;
        }
        if (!nbs.empty()) {
            info.same_group_neighbor_share = static_cast<double>(counts[labels[site]]) / static_cast<double>(nbs.size());
            info.gini = 1.0;
            for (int g = 0; g < 3; ++g) {
                const double p = static_cast<double>(counts[g]) / static_cast<double>(nbs.size());
                if (p > 0.0) info.entropy -= p * std::log2(p);
                info.gini -= p * p;
            }
        }

        int vacant = 0;
        for (int other : neigh[target]) if (other < n && empty[other]) ++vacant;
        info.vacancy_context = neigh[target].empty()
                                   ? 0.0
                                   : static_cast<double>(vacant) / static_cast<double>(neigh[target].size());
        const int sr = site / cfg.size;
        const int sc = site % cfg.size;
        const int tr = target / cfg.size;
        const int tc = target % cfg.size;
        const double dr = static_cast<double>(sr - tr);
        const double dc = static_cast<double>(sc - tc);
        info.distance_from_current = std::sqrt(dr * dr + dc * dc);
        return info;
    }

    std::map<int, std::string> sampled_candidate_reasons(const std::vector<CandidateInfo>& candidates, int chosen,
                                                         int unconstrained_best, int feasible_best,
                                                         const std::string& decision_id) const {
        std::map<int, std::string> reasons;
        auto add = [&](int target, const std::string& reason) {
            if (target == EMPTY) return;
            auto it = reasons.find(target);
            if (it == reasons.end()) reasons[target] = reason;
            else if (it->second.find(reason) == std::string::npos) it->second += "|" + reason;
        };

        const int limit = cfg.candidate_sample_size <= 0 ? std::numeric_limits<int>::max() : cfg.candidate_sample_size;
        if (static_cast<int>(candidates.size()) <= limit) {
            for (const auto& c : candidates) add(c.target, "all_candidates_small_or_limit");
            return reasons;
        }

        add(chosen, "chosen");
        add(unconstrained_best, "unconstrained_best");
        add(feasible_best, "feasible_best");

        std::vector<CandidateInfo> ordered = candidates;
        std::sort(ordered.begin(), ordered.end(), [](const CandidateInfo& a, const CandidateInfo& b) {
            return a.score < b.score;
        });
        for (const auto& c : ordered) {
            if (static_cast<int>(reasons.size()) >= limit) break;
            if (!c.improving || !c.affordable) add(c.target, "hard_negative");
        }

        std::vector<int> remaining;
        for (const auto& c : candidates) if (!reasons.count(c.target)) remaining.push_back(c.target);
        std::hash<std::string> hasher;
        std::mt19937 sampler(static_cast<std::uint32_t>(hasher(decision_id)));
        std::shuffle(remaining.begin(), remaining.end(), sampler);
        for (int target : remaining) {
            if (static_cast<int>(reasons.size()) >= limit) break;
            add(target, "random_negative");
        }
        return reasons;
    }

    void log_decision_and_candidates(std::ofstream& decision_log, std::ofstream& candidate_log,
                                     const std::string& decision_id, int step, int site, double current_satisfaction,
                                     double tau_t, bool moved, bool adapted, int old_label, int new_label,
                                     int chosen_target, double adaptation_norm, double relabel_margin,
                                     const std::vector<CandidateInfo>& candidates) const {
        if (!decision_log || !candidate_log) return;

        int acceptable = 0;
        int affordable = 0;
        int improving_unconstrained = 0;
        int improving_feasible = 0;
        int best_target = EMPTY;
        int feasible_best_target = EMPTY;
        double best_score = -std::numeric_limits<double>::infinity();
        double feasible_best_score = -std::numeric_limits<double>::infinity();
        double best_threshold = std::numeric_limits<double>::quiet_NaN();
        double feasible_threshold = std::numeric_limits<double>::quiet_NaN();
        double best_gap = std::numeric_limits<double>::quiet_NaN();
        double feasible_gap = std::numeric_limits<double>::quiet_NaN();
        bool best_affordable = true;

        for (const auto& c : candidates) {
            if (c.acceptable) ++acceptable;
            if (c.affordable) ++affordable;
            if (c.improving) ++improving_unconstrained;
            if (c.improving && c.affordable) ++improving_feasible;
            if (c.score > best_score) {
                best_score = c.score;
                best_target = c.target;
                best_threshold = c.local_wealth_mean;
                best_gap = c.affordability_gap;
                best_affordable = c.affordable;
            }
            if (c.affordable && c.score > feasible_best_score) {
                feasible_best_score = c.score;
                feasible_best_target = c.target;
                feasible_threshold = c.local_wealth_mean;
                feasible_gap = c.affordability_gap;
            }
        }

        const bool has_improving_unconstrained = improving_unconstrained > 0;
        const bool has_improving_feasible = improving_feasible > 0;
        const bool affordability_blocked =
            cfg.use_economic_constraint && has_improving_unconstrained && !has_improving_feasible;
        const bool preference_feasibility_conflict =
            cfg.use_economic_constraint && has_improving_unconstrained && best_target != EMPTY && !best_affordable;
        const double anchor_sim = cfg.variant == "with_influencer" && old_label >= 0 && old_label < 3
                                      ? cos(x[site], species_proto[old_label])
                                      : std::numeric_limits<double>::quiet_NaN();
        const double best_latent = cfg.variant == "baseline" ? std::numeric_limits<double>::quiet_NaN() : best_score;

        write_csv_row(decision_log, {
            decision_id,
            "structural",
            cfg.decision_log_experiment_family,
            condition_name(),
            cfg.variant,
            std::to_string(cfg.size),
            std::to_string(cfg.seed),
            std::to_string(step),
            std::to_string(agent_id[site]),
            std::to_string(site),
            std::to_string(site / cfg.size),
            std::to_string(site % cfg.size),
            std::to_string(old_label),
            num(site_wealth(site)),
            num(current_satisfaction),
            num(tau_t),
            "1",
            flag(moved),
            flag(!moved),
            flag(adapted),
            flag(old_label != new_label),
            std::to_string(old_label),
            std::to_string(new_label),
            std::to_string(candidates.size()),
            std::to_string(acceptable),
            std::to_string(affordable),
            std::to_string(improving_unconstrained),
            std::to_string(improving_feasible),
            num(best_score),
            num(feasible_best_score),
            best_target == EMPTY ? "" : std::to_string(best_target),
            feasible_best_target == EMPTY ? "" : std::to_string(feasible_best_target),
            chosen_target == EMPTY ? "" : std::to_string(chosen_target),
            flag(affordability_blocked),
            flag(affordability_blocked),
            "dissatisfied_agents",
            num(best_threshold),
            num(feasible_threshold),
            num(best_gap),
            num(feasible_gap),
            flag(has_improving_unconstrained),
            flag(has_improving_feasible),
            flag(preference_feasibility_conflict),
            std::to_string(cfg.gcn_layers),
            flag(cfg.variant == "with_influencer"),
            flag(cfg.social_graph_mode != "none" && cfg.social_weight > 0.0),
            num(anchor_sim),
            num(anchor_sim),
            cfg.variant == "baseline" ? "" : num(current_satisfaction),
            num(best_latent),
            adapted ? num(adaptation_norm) : "",
            adapted ? num(relabel_margin) : ""
        });

        const auto reasons = sampled_candidate_reasons(candidates, chosen_target, best_target, feasible_best_target,
                                                       decision_id);
        int candidate_id = 0;
        for (const auto& c : candidates) {
            auto it = reasons.find(c.target);
            if (it == reasons.end()) continue;
            write_csv_row(candidate_log, {
                decision_id,
                std::to_string(candidate_id++),
                std::to_string(c.target),
                std::to_string(c.target / cfg.size),
                std::to_string(c.target % cfg.size),
                flag(c.target == chosen_target),
                flag(c.target == best_target),
                flag(c.target == feasible_best_target),
                flag(c.affordable),
                flag(c.acceptable),
                flag(c.improving),
                num(c.score),
                num(c.same_type_ratio),
                num(c.latent_similarity),
                num(c.local_wealth_mean),
                num(c.affordability_gap),
                std::to_string(c.neighbor_count),
                num(c.same_group_neighbor_share),
                num(c.entropy),
                num(c.gini),
                num(c.vacancy_context),
                num(c.distance_from_current),
                it->second
            });
        }
    }

    void log_pre_decision_snapshot(std::ofstream& snapshot_decision_log, std::ofstream& snapshot_candidate_log,
                                   std::ofstream& snapshot_grid_log, const std::string& decision_id, int step,
                                   int site, double current_satisfaction, double tau_t, int chosen_target,
                                   const std::vector<CandidateInfo>& candidates) const {
        if (!snapshot_decision_log || !snapshot_candidate_log || !snapshot_grid_log) return;

        int affordable = 0;
        int best_target = EMPTY;
        int feasible_best_target = EMPTY;
        double best_score = -std::numeric_limits<double>::infinity();
        double feasible_best_score = -std::numeric_limits<double>::infinity();
        for (const auto& c : candidates) {
            if (c.affordable) ++affordable;
            if (c.score > best_score) {
                best_score = c.score;
                best_target = c.target;
            }
            if (c.affordable && c.score > feasible_best_score) {
                feasible_best_score = c.score;
                feasible_best_target = c.target;
            }
        }

        const std::string tag = run_tag();
        write_csv_row(snapshot_decision_log, {
            tag,
            decision_id,
            "structural",
            condition_name(),
            cfg.variant,
            std::to_string(cfg.size),
            std::to_string(cfg.seed),
            std::to_string(step),
            std::to_string(agent_id[site]),
            std::to_string(site),
            std::to_string(site / cfg.size),
            std::to_string(site % cfg.size),
            std::to_string(labels[site]),
            snapshot_num(site_wealth(site)),
            snapshot_num(current_satisfaction),
            snapshot_num(tau_t),
            flag(cfg.use_economic_constraint),
            structural_condition_id(cfg),
            structural_condition_display(cfg),
            structural_core_condition(cfg),
            flag(is_core_structural_condition(cfg))
        });

        for (int s = 0; s < n; ++s) {
            write_csv_row(snapshot_grid_log, {
                tag,
                decision_id,
                std::to_string(s),
                std::to_string(s / cfg.size),
                std::to_string(s % cfg.size),
                flag(!empty[s]),
                std::to_string(agent_id[s]),
                std::to_string(empty[s] ? EMPTY : labels[s]),
                snapshot_num(site_wealth(s)),
                flag(empty[s])
            });
        }

        const auto reasons = sampled_candidate_reasons(candidates, chosen_target, best_target, feasible_best_target,
                                                       decision_id);
        const double size_denom = safe_denominator(static_cast<double>(cfg.size), 1.0);
        const double cells = safe_denominator(static_cast<double>(n), 1.0);
        const double agent_wealth = site_wealth(site);
        const double wealth_abs = safe_denominator(std::abs(agent_wealth), 1.0);
        const double num_vacant = static_cast<double>(candidates.size());
        const double num_affordable = static_cast<double>(affordable);
        const double vacant_safe = safe_denominator(num_vacant, 1.0);
        const double vacant_candidate_share = num_vacant / cells;
        const double affordable_candidate_share = num_affordable / cells;
        const double affordable_fraction_of_vacant = num_affordable / vacant_safe;
        const int current_row = site / cfg.size;
        const int current_col = site % cfg.size;

        int candidate_id = 0;
        for (const auto& c : candidates) {
            const int target_row = c.target / cfg.size;
            const int target_col = c.target % cfg.size;
            const auto reason_it = reasons.find(c.target);
            const std::string reason = reason_it == reasons.end() ? "" : reason_it->second;
            write_csv_row(snapshot_candidate_log, {
                tag,
                decision_id,
                std::to_string(candidate_id++),
                std::to_string(c.target),
                std::to_string(target_row),
                std::to_string(target_col),
                flag(reason_it != reasons.end()),
                flag(c.target == chosen_target),
                flag(c.affordable),
                flag(c.acceptable),
                flag(c.improving),
                snapshot_num(c.same_type_ratio),
                snapshot_num(c.local_wealth_mean),
                snapshot_num(c.affordability_gap),
                std::to_string(c.neighbor_count),
                snapshot_num(c.same_group_neighbor_share),
                snapshot_num(c.entropy),
                snapshot_num(c.gini),
                snapshot_num(c.vacancy_context),
                snapshot_num(c.distance_from_current),
                snapshot_num(current_satisfaction),
                snapshot_num(tau_t),
                snapshot_num(agent_wealth),
                std::to_string(cfg.size),
                std::to_string(step),
                std::to_string(labels[site]),
                std::to_string(site),
                std::to_string(current_row),
                std::to_string(current_col),
                std::to_string(candidates.size()),
                std::to_string(affordable),
                snapshot_num(vacant_candidate_share),
                snapshot_num(affordable_candidate_share),
                snapshot_num(affordable_fraction_of_vacant),
                snapshot_num(static_cast<double>(target_row) / size_denom),
                snapshot_num(static_cast<double>(target_col) / size_denom),
                snapshot_num(static_cast<double>(current_row) / size_denom),
                snapshot_num(static_cast<double>(current_col) / size_denom),
                snapshot_num(static_cast<double>(c.target) / cells),
                snapshot_num(c.distance_from_current / size_denom),
                snapshot_num(static_cast<double>(step) / cells),
                snapshot_num(c.affordability_gap / wealth_abs),
                snapshot_num(agent_wealth - c.local_wealth_mean),
                snapshot_num(c.local_wealth_mean / wealth_abs),
                reason
            });
        }
    }

    std::array<double, 3> color_weights(const Vec& emb) const {
        std::array<double, 3> sims{cos(emb, species_proto[0]), cos(emb, species_proto[1]), cos(emb, species_proto[2])};
        const double m = *std::max_element(sims.begin(), sims.end());
        std::array<double, 3> ex{};
        double sum = 0.0;
        for (int i = 0; i < 3; ++i) {
            ex[i] = std::exp(4.0 * (sims[i] - m));
            sum += ex[i];
        }
        for (double& value : ex) value /= sum;
        return ex;
    }

    std::unordered_map<int, Vec> build_agent_map(const std::vector<int>& ids, const std::vector<bool>& is_empty,
                                                 const std::vector<Vec>& emb) const {
        std::unordered_map<int, Vec> out;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (!is_empty[i] && ids[i] != EMPTY) out[ids[i]] = emb[i];
        }
        return out;
    }

    double compute_agent_drift(const std::unordered_map<int, Vec>& prev_map,
                               const std::unordered_map<int, Vec>& new_map) const {
        double drift = 0.0;
        int count = 0;
        for (const auto& kv : prev_map) {
            auto it = new_map.find(kv.first);
            if (it == new_map.end()) continue;
            ++count;
            Vec diff(cfg.emb_dim, 0.0);
            for (int k = 0; k < cfg.emb_dim; ++k) diff[k] = it->second[k] - kv.second[k];
            drift += norm(diff);
        }
        return count ? drift / static_cast<double>(count) : 0.0;
    }

    ClusterStats compute_final_clusters() const {
        ClusterStats stats;
        std::vector<char> visited(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            if (empty[i] || visited[i]) continue;
            const int g = labels[i];
            if (g < 0 || g > 2) continue;

            int comp_size = 0;
            std::vector<int> stack{i};
            visited[i] = 1;
            while (!stack.empty()) {
                const int u = stack.back();
                stack.pop_back();
                ++comp_size;
                for (int v : neigh[u]) {
                    if (v >= n || visited[v] || empty[v] || labels[v] != g) continue;
                    visited[v] = 1;
                    stack.push_back(v);
                }
            }

            stats.total_clusters += 1;
            stats.num_clusters[g] += 1;
            stats.total_cells[g] += comp_size;
            stats.largest_cluster[g] = std::max(stats.largest_cluster[g], comp_size);
            stats.cluster_sizes[g].push_back(comp_size);
        }

        for (int g = 0; g < 3; ++g) {
            std::sort(stats.cluster_sizes[g].begin(), stats.cluster_sizes[g].end(), std::greater<int>());
            stats.largest_cluster_fraction[g] =
                stats.total_cells[g] > 0 ? static_cast<double>(stats.largest_cluster[g]) / static_cast<double>(stats.total_cells[g]) : 0.0;
        }
        return stats;
    }

    FinalMetrics compute_final_metrics() const {
        std::vector<double> local_var;
        std::vector<double> local_same_type;
        std::vector<double> local_mean_wealth;
        std::vector<double> occupied_wealth;
        occupied_wealth.reserve(static_cast<size_t>(n));

        for (int i = 0; i < n; ++i) {
            if (empty[i]) continue;
            occupied_wealth.push_back(site_wealth(i));
            const auto nbs = occupied_residential_neighbors(i);
            if (nbs.empty()) continue;

            double wealth_sum = 0.0;
            int same = 0;
            std::vector<double> neigh_wealth;
            neigh_wealth.reserve(nbs.size());
            for (int other : nbs) {
                const double w = site_wealth(other);
                neigh_wealth.push_back(w);
                wealth_sum += w;
                if (labels[other] == labels[i]) ++same;
            }

            const double mean_w = wealth_sum / static_cast<double>(neigh_wealth.size());
            double variance = 0.0;
            for (double w : neigh_wealth) {
                const double diff = w - mean_w;
                variance += diff * diff;
            }
            variance /= static_cast<double>(neigh_wealth.size());

            local_var.push_back(variance);
            local_same_type.push_back(static_cast<double>(same) / static_cast<double>(nbs.size()));
            local_mean_wealth.push_back(mean_w);
        }

        FinalMetrics out;
        if (!local_var.empty()) {
            out.mean_local_wealth_variance =
                std::accumulate(local_var.begin(), local_var.end(), 0.0) / static_cast<double>(local_var.size());
        }
        if (local_same_type.size() >= 2) {
            const double mean_x =
                std::accumulate(local_same_type.begin(), local_same_type.end(), 0.0) / static_cast<double>(local_same_type.size());
            const double mean_y =
                std::accumulate(local_mean_wealth.begin(), local_mean_wealth.end(), 0.0) / static_cast<double>(local_mean_wealth.size());
            double cov = 0.0;
            double var_x = 0.0;
            double var_y = 0.0;
            for (size_t idx = 0; idx < local_same_type.size(); ++idx) {
                const double dx = local_same_type[idx] - mean_x;
                const double dy = local_mean_wealth[idx] - mean_y;
                cov += dx * dy;
                var_x += dx * dx;
                var_y += dy * dy;
            }
            if (var_x > 1e-12 && var_y > 1e-12) out.same_type_wealth_corr = cov / std::sqrt(var_x * var_y);
        }

        if (occupied_wealth.size() >= 2) {
            const double mean_w =
                std::accumulate(occupied_wealth.begin(), occupied_wealth.end(), 0.0) / static_cast<double>(occupied_wealth.size());
            double denom = 0.0;
            double numer = 0.0;
            double weight_sum = 0.0;
            for (int i = 0; i < n; ++i) {
                if (empty[i]) continue;
                const double wi = site_wealth(i) - mean_w;
                denom += wi * wi;
                for (int j : neigh[i]) {
                    if (j >= n || empty[j]) continue;
                    numer += wi * (site_wealth(j) - mean_w);
                    weight_sum += 1.0;
                }
            }
            if (denom > 1e-12 && weight_sum > 0.0) {
                out.wealth_moran_like = (static_cast<double>(occupied_wealth.size()) / weight_sum) * (numer / denom);
            }
        }

        out.mean_social_degree = mean_social_degree();
        out.num_social_edges = social_edge_count();
        return out;
    }

    ConvergenceStatus convergence_status_at(const std::vector<StepMetrics>& metrics,
                                            std::size_t end_index_exclusive) const {
        ConvergenceStatus out;
        if (cfg.convergence_window <= 0 || cfg.convergence_move_rate_threshold < 0.0) return out;
        if (end_index_exclusive > metrics.size()) return out;

        const std::size_t required_steps =
            static_cast<std::size_t>(std::max(cfg.convergence_window, std::max(1, cfg.convergence_min_steps)));
        if (end_index_exclusive < required_steps) return out;

        const std::size_t window = static_cast<std::size_t>(cfg.convergence_window);
        const std::size_t begin = end_index_exclusive - window;
        double max_move_rate = 0.0;
        double blocked_sum = 0.0;
        double min_blocked_rate = std::numeric_limits<double>::infinity();
        double max_blocked_rate = -std::numeric_limits<double>::infinity();
        double min_entropy = std::numeric_limits<double>::infinity();
        double max_entropy = -std::numeric_limits<double>::infinity();
        double min_drift = std::numeric_limits<double>::infinity();
        double max_drift = -std::numeric_limits<double>::infinity();

        for (std::size_t idx = begin; idx < end_index_exclusive; ++idx) {
            const auto& row = metrics[idx];
            max_move_rate = std::max(max_move_rate, row.move_rate);
            blocked_sum += row.blocked_move_rate;
            min_blocked_rate = std::min(min_blocked_rate, row.blocked_move_rate);
            max_blocked_rate = std::max(max_blocked_rate, row.blocked_move_rate);
            min_entropy = std::min(min_entropy, row.entropy);
            max_entropy = std::max(max_entropy, row.entropy);
            min_drift = std::min(min_drift, row.drift);
            max_drift = std::max(max_drift, row.drift);
        }

        if (max_move_rate > cfg.convergence_move_rate_threshold) return out;
        if (cfg.convergence_blocked_rate_range_threshold >= 0.0 &&
            (max_blocked_rate - min_blocked_rate) > cfg.convergence_blocked_rate_range_threshold) {
            return out;
        }
        if (cfg.convergence_entropy_range_threshold >= 0.0 &&
            (max_entropy - min_entropy) > cfg.convergence_entropy_range_threshold) {
            return out;
        }
        if (cfg.convergence_drift_range_threshold >= 0.0 &&
            (max_drift - min_drift) > cfg.convergence_drift_range_threshold) {
            return out;
        }
        out.reached = true;
        const double blocked_mean = blocked_sum / static_cast<double>(window);
        out.reason = blocked_mean >= cfg.convergence_jammed_blocked_rate_threshold ? "jammed_blocked" : "low_mobility";
        return out;
    }

    int first_convergence_step(const std::vector<StepMetrics>& metrics) const {
        if (cfg.convergence_window <= 0 || cfg.convergence_move_rate_threshold < 0.0) return 0;
        for (std::size_t end = 1; end <= metrics.size(); ++end) {
            if (convergence_status_at(metrics, end).reached) {
                return metrics[end - 1].step;
            }
        }
        return 0;
    }

    RecentWindowSummary summarize_recent_window(const std::vector<StepMetrics>& metrics) const {
        RecentWindowSummary out;
        if (metrics.empty()) return out;

        const int desired_window =
            cfg.convergence_window > 0 ? cfg.convergence_window : std::min<int>(10, static_cast<int>(metrics.size()));
        out.window_used = std::max(1, std::min(desired_window, static_cast<int>(metrics.size())));
        const std::size_t begin = metrics.size() - static_cast<std::size_t>(out.window_used);

        double move_sum = 0.0;
        double blocked_sum = 0.0;
        double min_blocked_rate = std::numeric_limits<double>::infinity();
        double max_blocked_rate = -std::numeric_limits<double>::infinity();
        double min_entropy = std::numeric_limits<double>::infinity();
        double max_entropy = -std::numeric_limits<double>::infinity();
        double min_drift = std::numeric_limits<double>::infinity();
        double max_drift = -std::numeric_limits<double>::infinity();

        for (std::size_t idx = begin; idx < metrics.size(); ++idx) {
            const auto& row = metrics[idx];
            move_sum += row.move_rate;
            blocked_sum += row.blocked_move_rate;
            out.move_rate_max = std::max(out.move_rate_max, row.move_rate);
            min_blocked_rate = std::min(min_blocked_rate, row.blocked_move_rate);
            max_blocked_rate = std::max(max_blocked_rate, row.blocked_move_rate);
            min_entropy = std::min(min_entropy, row.entropy);
            max_entropy = std::max(max_entropy, row.entropy);
            min_drift = std::min(min_drift, row.drift);
            max_drift = std::max(max_drift, row.drift);
        }

        const double denom = static_cast<double>(out.window_used);
        out.move_rate_mean = move_sum / denom;
        out.blocked_move_rate_mean = blocked_sum / denom;
        out.blocked_move_rate_range = max_blocked_rate - min_blocked_rate;
        out.entropy_range = max_entropy - min_entropy;
        out.entropy_delta = metrics.back().entropy - metrics[begin].entropy;
        out.drift_range = max_drift - min_drift;
        return out;
    }

    std::vector<StepMetrics> run(std::vector<FrameSnapshot>& frames) {
        std::vector<StepMetrics> metrics;
        metrics.reserve(static_cast<size_t>(cfg.steps));
        const int max_steps = std::max(1, cfg.steps);
        std::ofstream decision_log;
        std::ofstream candidate_log;
        std::ofstream snapshot_decision_log;
        std::ofstream snapshot_candidate_log;
        std::ofstream snapshot_grid_log;
        int snapshot_decisions_written = 0;
        const std::string tag = run_tag();
        if (cfg.log_decisions) {
            fs::create_directories(cfg.decision_log_dir);
            decision_log.open(fs::path(cfg.decision_log_dir) / ("decision_events_" + tag + ".csv"));
            candidate_log.open(fs::path(cfg.decision_log_dir) / ("candidate_events_" + tag + ".csv"));
            write_decision_header(decision_log);
            write_candidate_header(candidate_log);
        }
        if (cfg.log_pre_decision_snapshots) {
            fs::create_directories(cfg.snapshot_log_dir);
            const fs::path snapshot_dir(cfg.snapshot_log_dir);
            snapshot_decision_log.open(snapshot_dir / ("pre_decision_snapshots_" + tag + ".csv"));
            snapshot_candidate_log.open(snapshot_dir / ("pre_decision_candidates_" + tag + ".csv"));
            snapshot_grid_log.open(snapshot_dir / ("pre_decision_grid_" + tag + ".csv"));
            write_snapshot_decision_header(snapshot_decision_log);
            write_snapshot_candidate_header(snapshot_candidate_log);
            write_snapshot_grid_header(snapshot_grid_log);
        }

        for (int t = 1; t <= max_steps; ++t) {
            if (cfg.rebuild_social_graph_each_step) social_graph = build_social_graph();

            const auto site_by_agent = build_site_by_agent();
            const auto e_prev = propagate();

            std::vector<double> sat;
            sat.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                if (empty[i]) continue;
                sat.push_back(cfg.variant == "baseline" ? same_type_ratio(i) : latent_satisfaction(i, e_prev));
            }
            const double tau_t = adaptive_tau(sat);
            const int occupied_agents = static_cast<int>(sat.size());

            auto new_x = x;
            auto new_labels = labels;
            auto new_empty = empty;
            auto new_links = infl_link;
            auto new_agent = agent_id;
            std::vector<int> empties;
            for (int i = 0; i < n; ++i) if (empty[i]) empties.push_back(i);

            int moves = 0;
            int blocked_moves = 0;
            int dissatisfied = 0;
            int improving_unconstrained_agents = 0;
            int improving_feasible_agents = 0;
            int affordability_blocked_agents = 0;
            int sat_idx = 0;

            for (int i = 0; i < n; ++i) {
                if (empty[i]) continue;
                const double s_i = sat[sat_idx++];
                if (s_i >= tau_t) continue;
                ++dissatisfied;
                const int old_label = labels[i];
                const std::string decision_id = tag + "_t" + std::to_string(t) + "_a" + std::to_string(agent_id[i]);
                std::vector<CandidateInfo> candidate_infos;
                candidate_infos.reserve(empties.size());
                for (int target : empties) {
                    candidate_infos.push_back(make_candidate_info(i, target, s_i, tau_t, e_prev));
                }
                auto maybe_log_snapshot = [&](int chosen_target) {
                    if (!cfg.log_pre_decision_snapshots) return;
                    if (cfg.snapshot_max_steps >= 0 && t > cfg.snapshot_max_steps) return;
                    if (cfg.snapshot_max_decisions >= 0 && snapshot_decisions_written >= cfg.snapshot_max_decisions) return;
                    log_pre_decision_snapshot(snapshot_decision_log, snapshot_candidate_log, snapshot_grid_log,
                                              decision_id, t, i, s_i, tau_t, chosen_target, candidate_infos);
                    ++snapshot_decisions_written;
                };

                if (cfg.variant == "baseline") {
                    if (empties.empty()) {
                        maybe_log_snapshot(EMPTY);
                        log_decision_and_candidates(decision_log, candidate_log, decision_id, t, i, s_i, tau_t,
                                                    false, false, old_label, old_label, EMPTY, 0.0, 0.0,
                                                    candidate_infos);
                        continue;
                    }

                    std::vector<int> acceptable;
                    for (int target : empties) {
                        if (same_type_ratio_if_moved(i, target) >= tau_t) acceptable.push_back(target);
                    }
                    const bool has_improving_unconstrained = !acceptable.empty();
                    if (has_improving_unconstrained) ++improving_unconstrained_agents;

                    std::vector<int> feasible_choices;
                    std::vector<int> improving_feasible;
                    if (cfg.use_economic_constraint) {
                        improving_feasible.reserve(acceptable.size());
                        for (int target : acceptable) {
                            if (is_move_affordable(i, target)) improving_feasible.push_back(target);
                        }
                        if (cfg.baseline_move_policy == "legacy_fallback_random") {
                            const std::vector<int>& preferred = acceptable.empty() ? empties : acceptable;
                            for (int target : preferred) {
                                if (is_move_affordable(i, target)) feasible_choices.push_back(target);
                            }
                        } else {
                            feasible_choices = improving_feasible;
                        }
                    } else {
                        improving_feasible = acceptable;
                        feasible_choices =
                            cfg.baseline_move_policy == "legacy_fallback_random"
                                ? (acceptable.empty() ? empties : acceptable)
                                : acceptable;
                    }

                    const bool has_improving_feasible = !improving_feasible.empty();
                    if (has_improving_feasible) ++improving_feasible_agents;
                    if (cfg.use_economic_constraint && has_improving_unconstrained && !has_improving_feasible) {
                        ++blocked_moves;
                        ++affordability_blocked_agents;
                    }
                    if (feasible_choices.empty()) {
                        maybe_log_snapshot(EMPTY);
                        log_decision_and_candidates(decision_log, candidate_log, decision_id, t, i, s_i, tau_t,
                                                    false, false, old_label, old_label, EMPTY, 0.0, 0.0,
                                                    candidate_infos);
                        continue;
                    }

                    std::uniform_int_distribution<int> pick(0, static_cast<int>(feasible_choices.size()) - 1);
                    const int target = feasible_choices[pick(gen)];
                    maybe_log_snapshot(target);
                    log_decision_and_candidates(decision_log, candidate_log, decision_id, t, i, s_i, tau_t,
                                                true, false, old_label, old_label, target, 0.0, 0.0,
                                                candidate_infos);
                    ++moves;
                    new_x[target] = x[i];
                    new_labels[target] = labels[i];
                    new_empty[target] = false;
                    new_empty[i] = true;
                    new_labels[i] = EMPTY;
                    new_x[i] = Vec(cfg.emb_dim, 0.0);
                    new_agent[target] = agent_id[i];
                    new_agent[i] = EMPTY;
                    empties.erase(std::remove(empties.begin(), empties.end(), target), empties.end());
                    empties.push_back(i);
                    continue;
                }

                int best_target = EMPTY;
                double best_score = -std::numeric_limits<double>::infinity();
                int best_feasible_target = EMPTY;
                double best_feasible_score = -std::numeric_limits<double>::infinity();
                for (int target : empties) {
                    const double score = relocation_score(i, target, e_prev);
                    if (score > best_score) {
                        best_score = score;
                        best_target = target;
                    }
                    if (is_move_affordable(i, target) && score > best_feasible_score) {
                        best_feasible_score = score;
                        best_feasible_target = target;
                    }
                }

                const bool has_improving_unconstrained = best_target != EMPTY && best_score > s_i + cfg.epsilon;
                const bool has_improving_feasible =
                    best_feasible_target != EMPTY && best_feasible_score > s_i + cfg.epsilon;
                if (has_improving_unconstrained) ++improving_unconstrained_agents;
                if (has_improving_feasible) ++improving_feasible_agents;
                if (cfg.use_economic_constraint && has_improving_unconstrained && !has_improving_feasible) {
                    ++blocked_moves;
                    ++affordability_blocked_agents;
                }

                if (has_improving_feasible) {
                    ++moves;
                    const int target = best_feasible_target;
                    maybe_log_snapshot(target);
                    log_decision_and_candidates(decision_log, candidate_log, decision_id, t, i, s_i, tau_t,
                                                true, false, old_label, old_label, target, 0.0, 0.0,
                                                candidate_infos);
                    new_x[target] = x[i];
                    new_labels[target] = labels[i];
                    new_empty[target] = false;
                    new_empty[i] = true;
                    new_labels[i] = EMPTY;
                    new_x[i] = Vec(cfg.emb_dim, 0.0);
                    new_agent[target] = agent_id[i];
                    new_agent[i] = EMPTY;
                    auto it = new_links.find(i);
                    if (it != new_links.end()) {
                        const int link = it->second;
                        new_links.erase(it);
                        new_links[target] = link;
                    }
                    empties.erase(std::remove(empties.begin(), empties.end(), target), empties.end());
                    empties.push_back(i);
                    continue;
                }

                const auto src = propagation_sources_for_site(i, site_by_agent);
                Vec agg;
                bool adapted_flag = false;
                double adaptation_norm = 0.0;
                double relabel_margin = 0.0;
                int new_label_value = old_label;
                if (weighted_source_mean(e_prev, src, agg)) {
                    Vec adapted(cfg.emb_dim, 0.0);
                    for (int k = 0; k < cfg.emb_dim; ++k) adapted[k] = e_prev[i][k] + cfg.lam * (agg[k] - e_prev[i][k]);
                    new_x[i] = normalize(adapted);
                    std::array<double, 3> sims{
                        cos(new_x[i], species_proto[0]),
                        cos(new_x[i], species_proto[1]),
                        cos(new_x[i], species_proto[2]),
                    };
                    auto sorted_sims = sims;
                    std::sort(sorted_sims.begin(), sorted_sims.end(), std::greater<double>());
                    relabel_margin = sorted_sims[0] - sorted_sims[1];
                    Vec diff(cfg.emb_dim, 0.0);
                    for (int k = 0; k < cfg.emb_dim; ++k) diff[k] = new_x[i][k] - e_prev[i][k];
                    adaptation_norm = norm(diff);
                    adapted_flag = true;
                    const int g = static_cast<int>(std::distance(sims.begin(), std::max_element(sims.begin(), sims.end())));
                    new_label_value = g;
                    new_labels[i] = g;
                    if (cfg.variant == "with_influencer") new_links[i] = influencers[g];
                }
                maybe_log_snapshot(EMPTY);
                log_decision_and_candidates(decision_log, candidate_log, decision_id, t, i, s_i, tau_t,
                                            false, adapted_flag, old_label, new_label_value, EMPTY,
                                            adaptation_norm, relabel_margin, candidate_infos);
            }

            for (int g = 0; g < 3; ++g) new_x[influencers[g]] = species_proto[g];

            const auto prev_map = build_agent_map(agent_id, empty, e_prev);
            x.swap(new_x);
            labels.swap(new_labels);
            empty.swap(new_empty);
            infl_link.swap(new_links);
            agent_id.swap(new_agent);

            const auto e_new = propagate();
            if (cfg.record_frames) {
                frames.push_back({t, render_frame(e_new)});
            }
            const auto new_map = build_agent_map(agent_id, empty, e_new);
            double drift = compute_agent_drift(prev_map, new_map);
            if (cfg.variant == "baseline") {
                drift = 0.0;
#ifndef NDEBUG
                assert(drift == 0.0 && "baseline drift must be exactly zero by definition");
#endif
            }

            std::vector<double> ent_vals;
            std::vector<double> gini_vals;
            for (int i = 0; i < n; ++i) {
                if (empty[i]) continue;
                const auto nbs = occupied_residential_neighbors(i);
                if (nbs.empty()) continue;
                std::array<double, 3> p{};
                for (int g = 0; g < 3; ++g) {
                    int count = 0;
                    for (int other : nbs) if (labels[other] == g) ++count;
                    p[g] = static_cast<double>(count) / static_cast<double>(nbs.size());
                }
                double ent = 0.0;
                double gini = 1.0;
                for (double value : p) {
                    if (value > 0.0) ent -= value * std::log2(value);
                    gini -= value * value;
                }
                ent_vals.push_back(ent);
                gini_vals.push_back(gini);
            }

            const double ent = ent_vals.empty() ? 0.0 : std::accumulate(ent_vals.begin(), ent_vals.end(), 0.0) / static_cast<double>(ent_vals.size());
            const double gini = gini_vals.empty() ? 0.0 : std::accumulate(gini_vals.begin(), gini_vals.end(), 0.0) / static_cast<double>(gini_vals.size());
            const double blocked_rate = dissatisfied > 0 ? static_cast<double>(blocked_moves) / static_cast<double>(dissatisfied) : 0.0;
            const double move_rate = occupied_agents > 0 ? static_cast<double>(moves) / static_cast<double>(occupied_agents) : 0.0;
            const double blocked_per_occupied =
                occupied_agents > 0 ? static_cast<double>(blocked_moves) / static_cast<double>(occupied_agents) : 0.0;
            const double affordability_blocked_share =
                dissatisfied > 0 ? static_cast<double>(affordability_blocked_agents) / static_cast<double>(dissatisfied) : 0.0;
            metrics.push_back({
                t,
                moves,
                dissatisfied,
                blocked_moves,
                blocked_rate,
                tau_t,
                ent,
                gini,
                drift,
                occupied_agents,
                move_rate,
                blocked_per_occupied,
                improving_unconstrained_agents,
                improving_feasible_agents,
                affordability_blocked_agents,
                affordability_blocked_share,
            });

            if (cfg.snapshot_stop_after_limit && cfg.log_pre_decision_snapshots && cfg.snapshot_max_decisions >= 0 &&
                snapshot_decisions_written >= cfg.snapshot_max_decisions) {
                break;
            }
            if (cfg.stop_policy == "convergence" && convergence_status_at(metrics, metrics.size()).reached) {
                break;
            }
        }
        return metrics;
    }
};

std::string influence_topology(const SimConfig& cfg) {
    return cfg.social_graph_mode == "none" ? "local_only" : "multilayer";
}

std::string structural_condition(const SimConfig& cfg) {
    return influence_topology(cfg) + std::string(cfg.use_economic_constraint ? "_econ" : "_noecon");
}

constexpr int kCoreStructuralSteps = 16;
constexpr int kRevisedStructuralMaxSteps = 500;
constexpr int kRevisedStructuralLongHorizonSteps = 500;
constexpr int kRevisedStructuralConvergenceWindow = 10;
constexpr int kRevisedStructuralConvergenceMinSteps = 20;
constexpr double kRevisedStructuralConvergenceMoveRateThreshold = 0.01;
constexpr double kRevisedStructuralConvergenceBlockedRateRangeThreshold = -1.0;
constexpr double kRevisedStructuralJammedBlockedRateThreshold = 0.8;
constexpr double kDefaultStructuralVacancyFraction = 0.22;

std::vector<int> structural_seeds_for(const std::string& seed_set);

std::string step_timing_convention() { return "decision_counts__post_update_state"; }

std::string frame_state_convention() { return "post_update_state"; }

int legacy_steps_for_size(int size) {
    return size >= 120 ? 12 : 16;
}

std::string stop_policy_tag(const SimConfig& cfg) {
    std::ostringstream out;
    out << "sp_" << cfg.stop_policy << "_ms" << cfg.steps;
    if (cfg.stop_policy == "convergence") {
        out << "_cw" << cfg.convergence_window
            << "_cm" << trim_float(cfg.convergence_move_rate_threshold, 3);
        if (cfg.convergence_blocked_rate_range_threshold >= 0.0) {
            out << "_cb" << trim_float(cfg.convergence_blocked_rate_range_threshold, 3);
        }
        if (cfg.convergence_entropy_range_threshold >= 0.0) {
            out << "_ce" << trim_float(cfg.convergence_entropy_range_threshold, 3);
        }
        if (cfg.convergence_drift_range_threshold >= 0.0) {
            out << "_cd" << trim_float(cfg.convergence_drift_range_threshold, 3);
        }
    }
    return out.str();
}

std::string short_variant_tag(const std::string& variant) {
    if (variant == "baseline") return "b";
    if (variant == "with_influencer") return "wi";
    if (variant == "without_influencer") return "wo";
    return variant;
}

std::string short_similarity_tag(const std::string& similarity) {
    if (similarity == "cosine") return "c";
    if (similarity == "hybrid") return "h";
    if (similarity == "neg_l2") return "l2";
    return similarity;
}

std::string short_seed_set_tag(const std::string& seed_set) {
    if (seed_set == "legacy7") return "s7";
    if (seed_set == "revised30") return "s30";
    return seed_set;
}

std::string short_baseline_move_policy_tag(const std::string& policy) {
    if (policy == "legacy_fallback_random") return "lf";
    if (policy == "strict_acceptable_only") return "sa";
    return policy;
}

std::string short_empty_mode_tag(const std::string& mode) {
    if (mode == "perfect") return "p";
    if (mode == "neutral") return "n";
    if (mode == "zero") return "z";
    return mode;
}

std::string stop_policy_path_tag(const SimConfig& cfg) {
    std::ostringstream out;
    if (cfg.stop_policy == "convergence") {
        out << "cv" << cfg.steps << "w" << cfg.convergence_window;
        if (cfg.convergence_move_rate_threshold >= 0.0) {
            out << "m" << static_cast<int>(std::lround(cfg.convergence_move_rate_threshold * 1000.0));
        }
    } else {
        out << "fx" << cfg.steps;
    }
    return out.str();
}

std::string structural_study_scope(const SimConfig& cfg) {
    return cfg.study_scope.empty() ? "legacy" : cfg.study_scope;
}

bool is_core_structural_condition(const SimConfig& cfg) {
    if (cfg.social_graph_mode != "none") return false;
    if (cfg.variant == "baseline") return cfg.gcn_layers == 1;
    if (cfg.variant == "with_influencer") return cfg.gcn_layers == 1;
    return false;
}

std::string structural_core_condition(const SimConfig& cfg) {
    if (!is_core_structural_condition(cfg)) return "";
    const std::string econ = cfg.use_economic_constraint ? "econ" : "noecon";
    if (cfg.variant == "baseline") return "baseline + local_only + " + econ;
    if (cfg.variant == "with_influencer") return "with_influencer + L1 + local_only + " + econ;
    return "";
}

std::string structural_condition_display(const SimConfig& cfg) {
    std::ostringstream out;
    const std::string core = structural_core_condition(cfg);
    if (!core.empty()) {
        out << core;
    } else {
        out << cfg.variant;
        if (cfg.variant != "baseline" || cfg.gcn_layers != 1) out << " + L" << cfg.gcn_layers;
        out << " + " << influence_topology(cfg);
        if (cfg.social_graph_mode != "none") out << " + " << cfg.social_graph_mode;
        out << " + " << (cfg.use_economic_constraint ? "econ" : "noecon");
    }

    if (cfg.stop_policy == "convergence") {
        out << " + conv";
    } else if (cfg.steps != kCoreStructuralSteps) {
        out << " + T" << cfg.steps;
    }
    if (std::abs(cfg.affordability_margin) > 1e-12) {
        out << " + a=" << trim_float(cfg.affordability_margin, 2);
    }
    if (std::abs(cfg.empty_fraction - kDefaultStructuralVacancyFraction) > 1e-12) {
        out << " + vacancy=" << trim_float(cfg.empty_fraction, 2);
    }
    return out.str();
}

std::string structural_condition_id(const SimConfig& cfg) {
    std::ostringstream out;
    out << cfg.variant
        << "__L" << cfg.gcn_layers
        << "__sim_" << cfg.similarity
        << "__topo_" << influence_topology(cfg)
        << "__sg_" << cfg.social_graph_mode
        << "__sk" << cfg.social_k
        << "__sr" << trim_float(cfg.social_rewire_prob, 2)
        << "__rw" << trim_float(cfg.residential_weight, 2)
        << "__sw" << trim_float(cfg.social_weight, 2)
        << "__rsg" << (cfg.rebuild_social_graph_each_step ? 1 : 0)
        << "__econ" << (cfg.use_economic_constraint ? 1 : 0)
        << "__wm_" << cfg.wealth_mode
        << "__wmean" << trim_float(cfg.wealth_mean, 2)
        << "__wstd" << trim_float(cfg.wealth_std, 2)
        << "__ncm_" << cfg.neighborhood_cost_mode
        << "__am" << trim_float(cfg.affordability_margin, 2)
        << "__vf" << trim_float(cfg.empty_fraction, 2)
        << "__seedset_" << cfg.seed_set
        << "__" << stop_policy_tag(cfg);
    if (cfg.variant == "baseline" && cfg.baseline_move_policy != "legacy_fallback_random") {
        out << "__bmp_" << cfg.baseline_move_policy;
    }
    if (cfg.empty_neighbor_satisfaction_mode != "perfect") {
        out << "__ens_" << cfg.empty_neighbor_satisfaction_mode;
    }
    if (cfg.empty_target_acceptability_mode != "perfect") {
        out << "__eta_" << cfg.empty_target_acceptability_mode;
    }
    return out.str();
}

std::string fmt_legacy_tag(const SimConfig& cfg) {
    std::ostringstream out;
    out << cfg.variant << "_size" << cfg.size << "_seed" << cfg.seed << "_L" << cfg.gcn_layers << "_" << cfg.similarity;
    return out.str();
}

std::string fmt_structural_tag(const SimConfig& cfg) {
    std::ostringstream out;
    out << short_variant_tag(cfg.variant)
        << "_z" << cfg.size
        << "_r" << cfg.seed
        << "_l" << cfg.gcn_layers
        << "_" << short_similarity_tag(cfg.similarity)
        << "_" << short_social_mode_tag(cfg.social_graph_mode)
        << "_e" << (cfg.use_economic_constraint ? "1" : "0")
        << "_a" << static_cast<int>(std::lround(cfg.affordability_margin * 100.0))
        << "_v" << static_cast<int>(std::lround(cfg.empty_fraction * 100.0))
        << "_" << short_seed_set_tag(cfg.seed_set)
        << "_" << stop_policy_path_tag(cfg);
    if (cfg.variant == "baseline" && cfg.baseline_move_policy != "legacy_fallback_random") {
        out << "_bp" << short_baseline_move_policy_tag(cfg.baseline_move_policy);
    }
    if (cfg.empty_neighbor_satisfaction_mode != "perfect") {
        out << "_es" << short_empty_mode_tag(cfg.empty_neighbor_satisfaction_mode);
    }
    if (cfg.empty_target_acceptability_mode != "perfect") {
        out << "_et" << short_empty_mode_tag(cfg.empty_target_acceptability_mode);
    }
    return out.str();
}

void write_frame_svg(const fs::path& path, const std::vector<RGB>& frame, int size, int cell_px) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    const int w = size * cell_px;
    const int h = size * cell_px;
    out << "<svg xmlns='http://www.w3.org/2000/svg' width='" << w << "' height='" << h << "' viewBox='0 0 " << w << " " << h << "'>\n";
    out << "<rect width='100%' height='100%' fill='rgb(245,245,245)'/>\n";
    for (int idx = 0; idx < size * size; ++idx) {
        const int r = idx / size;
        const int c = idx % size;
        const auto [rr, gg, bb] = frame[idx];
        out << "<rect x='" << c * cell_px << "' y='" << r * cell_px << "' width='" << cell_px << "' height='" << cell_px
            << "' fill='rgb(" << rr << "," << gg << "," << bb << ")'/>\n";
    }
    out << "</svg>\n";
}

void write_legacy_metrics_csv(const fs::path& path, const std::vector<StepMetrics>& rows) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << "step,moves,tau,entropy,gini,drift\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& row : rows) {
        out << row.step << "," << row.moves << "," << row.tau << "," << row.entropy << "," << row.gini << "," << row.drift << "\n";
    }
}

std::string structural_metrics_header() {
    return "run_tag,study_scope,is_core_condition,core_condition,condition_id,condition_display,variant,size,seed,layers,similarity,"
           "influence_topology,structural_condition,social_graph_mode,social_k,social_rewire_prob,residential_weight,social_weight,"
           "rebuild_social_graph_each_step,use_economic_constraint,wealth_mode,wealth_mean,wealth_std,neighborhood_cost_mode,"
           "affordability_margin,baseline_move_policy,empty_neighbor_satisfaction_mode,empty_target_acceptability_mode,"
           "empty_fraction,seed_set,stop_policy,max_steps,convergence_window,convergence_min_steps,"
           "convergence_move_rate_threshold,convergence_blocked_rate_range_threshold,convergence_entropy_range_threshold,"
           "convergence_drift_range_threshold,convergence_jammed_blocked_rate_threshold,step,occupied_agents,moves,move_rate,"
           "dissatisfied_agents,blocked_moves,blocked_move_rate,blocked_moves_per_occupied,improving_unconstrained_agents,"
           "improving_feasible_agents,affordability_blocked_agents,affordability_blocked_share,tau,entropy,gini,drift,"
           "decision_occupied_agents,decision_dissatisfied_agents,decision_blocked_moves,decision_blocked_move_rate,"
           "decision_blocked_moves_per_occupied,decision_improving_unconstrained_agents,decision_improving_feasible_agents,"
           "decision_affordability_blocked_agents,decision_affordability_blocked_share,decision_tau,post_entropy,post_gini,"
           "post_drift,step_timing_convention,frame_state_convention\n";
}

std::string structural_metrics_row(const SimConfig& cfg, const std::string& run_tag, const StepMetrics& row) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << run_tag << ","
        << structural_study_scope(cfg) << ","
        << (is_core_structural_condition(cfg) ? 1 : 0) << ","
        << structural_core_condition(cfg) << ","
        << structural_condition_id(cfg) << ","
        << structural_condition_display(cfg) << ","
        << cfg.variant << ","
        << cfg.size << ","
        << cfg.seed << ","
        << cfg.gcn_layers << ","
        << cfg.similarity << ","
        << influence_topology(cfg) << ","
        << structural_condition(cfg) << ","
        << cfg.social_graph_mode << ","
        << cfg.social_k << ","
        << cfg.social_rewire_prob << ","
        << cfg.residential_weight << ","
        << cfg.social_weight << ","
        << (cfg.rebuild_social_graph_each_step ? 1 : 0) << ","
        << (cfg.use_economic_constraint ? 1 : 0) << ","
        << cfg.wealth_mode << ","
        << cfg.wealth_mean << ","
        << cfg.wealth_std << ","
        << cfg.neighborhood_cost_mode << ","
        << cfg.affordability_margin << ","
        << cfg.baseline_move_policy << ","
        << cfg.empty_neighbor_satisfaction_mode << ","
        << cfg.empty_target_acceptability_mode << ","
        << cfg.empty_fraction << ","
        << cfg.seed_set << ","
        << cfg.stop_policy << ","
        << cfg.steps << ","
        << cfg.convergence_window << ","
        << cfg.convergence_min_steps << ","
        << cfg.convergence_move_rate_threshold << ","
        << cfg.convergence_blocked_rate_range_threshold << ","
        << cfg.convergence_entropy_range_threshold << ","
        << cfg.convergence_drift_range_threshold << ","
        << cfg.convergence_jammed_blocked_rate_threshold << ","
        << row.step << ","
        << row.occupied_agents << ","
        << row.moves << ","
        << row.move_rate << ","
        << row.dissatisfied_agents << ","
        << row.blocked_moves << ","
        << row.blocked_move_rate << ","
        << row.blocked_moves_per_occupied << ","
        << row.improving_unconstrained_agents << ","
        << row.improving_feasible_agents << ","
        << row.affordability_blocked_agents << ","
        << row.affordability_blocked_share << ","
        << row.tau << ","
        << row.entropy << ","
        << row.gini << ","
        << row.drift << ","
        << row.occupied_agents << ","
        << row.dissatisfied_agents << ","
        << row.blocked_moves << ","
        << row.blocked_move_rate << ","
        << row.blocked_moves_per_occupied << ","
        << row.improving_unconstrained_agents << ","
        << row.improving_feasible_agents << ","
        << row.affordability_blocked_agents << ","
        << row.affordability_blocked_share << ","
        << row.tau << ","
        << row.entropy << ","
        << row.gini << ","
        << row.drift << ","
        << step_timing_convention() << ","
        << frame_state_convention();
    return out.str();
}

void write_structural_metrics_csv(const fs::path& path, const SimConfig& cfg, const std::string& run_tag,
                              const std::vector<StepMetrics>& rows) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << structural_metrics_header();
    for (const auto& row : rows) {
        out << structural_metrics_row(cfg, run_tag, row) << "\n";
    }
}

std::string structural_final_runs_header() {
    return "run_tag,study_scope,is_core_condition,core_condition,condition_id,condition_display,variant,size,seed,layers,similarity,"
           "influence_topology,structural_condition,social_graph_mode,social_k,social_rewire_prob,residential_weight,social_weight,"
           "rebuild_social_graph_each_step,use_economic_constraint,wealth_mode,wealth_mean,wealth_std,neighborhood_cost_mode,"
           "affordability_margin,baseline_move_policy,empty_neighbor_satisfaction_mode,empty_target_acceptability_mode,"
           "empty_fraction,seed_set,stop_policy,max_steps,convergence_window,convergence_min_steps,"
           "convergence_move_rate_threshold,convergence_blocked_rate_range_threshold,convergence_entropy_range_threshold,"
           "convergence_drift_range_threshold,convergence_jammed_blocked_rate_threshold,final_step,stopping_step,"
           "final_occupied_agents,final_moves,final_move_rate,final_dissatisfied_agents,final_blocked_moves,"
           "final_blocked_move_rate,final_blocked_moves_per_occupied,final_improving_unconstrained_agents,"
           "final_improving_feasible_agents,final_affordability_blocked_agents,final_affordability_blocked_share,final_tau,"
           "final_entropy,final_gini,final_drift,final_decision_tau,final_post_entropy,final_post_gini,final_post_drift,"
           "step_timing_convention,frame_state_convention,mean_local_wealth_variance,"
           "same_type_wealth_corr,wealth_moran_like,blocked_move_burden,mean_social_degree,num_social_edges,converged_flag,"
           "first_convergence_step,recent_window_used,recent_move_rate_mean,recent_move_rate_max,recent_blocked_move_rate_mean,"
           "recent_blocked_move_rate_range,recent_entropy_range,recent_entropy_delta,recent_drift_range,stop_reason\n";
}

std::string structural_final_runs_row(const FinalRow& row) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << row.run_tag << ","
        << structural_study_scope(row.cfg) << ","
        << (is_core_structural_condition(row.cfg) ? 1 : 0) << ","
        << structural_core_condition(row.cfg) << ","
        << structural_condition_id(row.cfg) << ","
        << structural_condition_display(row.cfg) << ","
        << row.cfg.variant << "," << row.cfg.size << "," << row.cfg.seed << ","
        << row.cfg.gcn_layers << "," << row.cfg.similarity << "," << influence_topology(row.cfg) << ","
        << structural_condition(row.cfg) << "," << row.cfg.social_graph_mode << "," << row.cfg.social_k << ","
        << row.cfg.social_rewire_prob << "," << row.cfg.residential_weight << "," << row.cfg.social_weight << ","
        << (row.cfg.rebuild_social_graph_each_step ? 1 : 0) << ","
        << (row.cfg.use_economic_constraint ? 1 : 0) << "," << row.cfg.wealth_mode << "," << row.cfg.wealth_mean << ","
        << row.cfg.wealth_std << "," << row.cfg.neighborhood_cost_mode << "," << row.cfg.affordability_margin << ","
        << row.cfg.baseline_move_policy << "," << row.cfg.empty_neighbor_satisfaction_mode << ","
        << row.cfg.empty_target_acceptability_mode << "," << row.cfg.empty_fraction << "," << row.cfg.seed_set << ","
        << row.cfg.stop_policy << "," << row.cfg.steps << ","
        << row.cfg.convergence_window << "," << row.cfg.convergence_min_steps << ","
        << row.cfg.convergence_move_rate_threshold << "," << row.cfg.convergence_blocked_rate_range_threshold << ","
        << row.cfg.convergence_entropy_range_threshold << "," << row.cfg.convergence_drift_range_threshold << ","
        << row.cfg.convergence_jammed_blocked_rate_threshold << ","
        << row.m.step << "," << row.final_metrics.stopping_step << "," << row.m.occupied_agents << "," << row.m.moves << ","
        << row.m.move_rate << "," << row.m.dissatisfied_agents << "," << row.m.blocked_moves << ","
        << row.m.blocked_move_rate << "," << row.m.blocked_moves_per_occupied << ","
        << row.m.improving_unconstrained_agents << "," << row.m.improving_feasible_agents << ","
        << row.m.affordability_blocked_agents << "," << row.m.affordability_blocked_share << "," << row.m.tau << ","
        << row.m.entropy << "," << row.m.gini << "," << row.m.drift << "," << row.m.tau << "," << row.m.entropy << ","
        << row.m.gini << "," << row.m.drift << "," << step_timing_convention() << "," << frame_state_convention() << ","
        << row.final_metrics.mean_local_wealth_variance << "," << row.final_metrics.same_type_wealth_corr << ","
        << row.final_metrics.wealth_moran_like << ","
        << row.final_metrics.blocked_move_burden << "," << row.final_metrics.mean_social_degree << ","
        << row.final_metrics.num_social_edges << "," << row.final_metrics.converged_flag << ","
        << row.final_metrics.first_convergence_step << "," << row.final_metrics.recent_window_used << ","
        << row.final_metrics.recent_move_rate_mean << "," << row.final_metrics.recent_move_rate_max << ","
        << row.final_metrics.recent_blocked_move_rate_mean << "," << row.final_metrics.recent_blocked_move_rate_range << ","
        << row.final_metrics.recent_entropy_range << "," << row.final_metrics.recent_entropy_delta << ","
        << row.final_metrics.recent_drift_range << ","
        << row.final_metrics.stop_reason;
    return out.str();
}

std::string structural_cluster_summary_header() {
    return "run_tag,study_scope,is_core_condition,core_condition,condition_id,condition_display,variant,size,seed,layers,similarity,"
           "influence_topology,structural_condition,social_graph_mode,social_k,social_rewire_prob,residential_weight,social_weight,"
           "use_economic_constraint,wealth_mode,wealth_mean,wealth_std,neighborhood_cost_mode,affordability_margin,"
           "baseline_move_policy,empty_neighbor_satisfaction_mode,empty_target_acceptability_mode,empty_fraction,seed_set,"
           "stop_policy,max_steps,convergence_window,convergence_min_steps,"
           "convergence_move_rate_threshold,convergence_blocked_rate_range_threshold,convergence_entropy_range_threshold,"
           "convergence_drift_range_threshold,convergence_jammed_blocked_rate_threshold,total_clusters,num_clusters_red,"
           "num_clusters_green,num_clusters_blue,largest_red,largest_green,largest_blue,total_red,total_green,total_blue,"
           "frac_largest_red,frac_largest_green,frac_largest_blue\n";
}

std::string structural_cluster_summary_row(const FinalRow& row) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << row.run_tag << ","
        << structural_study_scope(row.cfg) << ","
        << (is_core_structural_condition(row.cfg) ? 1 : 0) << ","
        << structural_core_condition(row.cfg) << ","
        << structural_condition_id(row.cfg) << ","
        << structural_condition_display(row.cfg) << ","
        << row.cfg.variant << "," << row.cfg.size << "," << row.cfg.seed << ","
        << row.cfg.gcn_layers << "," << row.cfg.similarity << "," << influence_topology(row.cfg) << ","
        << structural_condition(row.cfg) << "," << row.cfg.social_graph_mode << "," << row.cfg.social_k << ","
        << row.cfg.social_rewire_prob << "," << row.cfg.residential_weight << "," << row.cfg.social_weight << ","
        << (row.cfg.use_economic_constraint ? 1 : 0) << "," << row.cfg.wealth_mode << "," << row.cfg.wealth_mean << ","
        << row.cfg.wealth_std << "," << row.cfg.neighborhood_cost_mode << "," << row.cfg.affordability_margin << ","
        << row.cfg.baseline_move_policy << "," << row.cfg.empty_neighbor_satisfaction_mode << ","
        << row.cfg.empty_target_acceptability_mode << "," << row.cfg.empty_fraction << "," << row.cfg.seed_set << ","
        << row.cfg.stop_policy << "," << row.cfg.steps << ","
        << row.cfg.convergence_window << "," << row.cfg.convergence_min_steps << ","
        << row.cfg.convergence_move_rate_threshold << "," << row.cfg.convergence_blocked_rate_range_threshold << ","
        << row.cfg.convergence_entropy_range_threshold << "," << row.cfg.convergence_drift_range_threshold << ","
        << row.cfg.convergence_jammed_blocked_rate_threshold << ","
        << row.clusters.total_clusters << "," << row.clusters.num_clusters[0] << "," << row.clusters.num_clusters[1] << ","
        << row.clusters.num_clusters[2] << "," << row.clusters.largest_cluster[0] << "," << row.clusters.largest_cluster[1]
        << "," << row.clusters.largest_cluster[2] << "," << row.clusters.total_cells[0] << "," << row.clusters.total_cells[1]
        << "," << row.clusters.total_cells[2] << "," << row.clusters.largest_cluster_fraction[0] << ","
        << row.clusters.largest_cluster_fraction[1] << "," << row.clusters.largest_cluster_fraction[2];
    return out.str();
}

std::string structural_cluster_distribution_header() {
    return "run_tag,study_scope,is_core_condition,core_condition,condition_id,condition_display,variant,size,seed,layers,similarity,"
           "influence_topology,structural_condition,social_graph_mode,social_k,social_rewire_prob,residential_weight,social_weight,"
           "use_economic_constraint,wealth_mode,wealth_mean,wealth_std,neighborhood_cost_mode,affordability_margin,"
           "baseline_move_policy,empty_neighbor_satisfaction_mode,empty_target_acceptability_mode,empty_fraction,seed_set,"
           "stop_policy,max_steps,convergence_window,convergence_min_steps,"
           "convergence_move_rate_threshold,convergence_blocked_rate_range_threshold,convergence_entropy_range_threshold,"
           "convergence_drift_range_threshold,convergence_jammed_blocked_rate_threshold,species,num_clusters,cluster_sizes\n";
}

std::vector<std::string> structural_cluster_distribution_rows(const FinalRow& row) {
    std::vector<std::string> out_rows;
    const std::array<std::string, 3> species_names{"red", "green", "blue"};
    for (int g = 0; g < 3; ++g) {
        std::ostringstream sizes;
        for (size_t idx = 0; idx < row.clusters.cluster_sizes[g].size(); ++idx) {
            if (idx) sizes << ";";
            sizes << row.clusters.cluster_sizes[g][idx];
        }

        std::ostringstream out;
        out << std::fixed << std::setprecision(6);
        out << row.run_tag << ","
            << structural_study_scope(row.cfg) << ","
            << (is_core_structural_condition(row.cfg) ? 1 : 0) << ","
            << structural_core_condition(row.cfg) << ","
            << structural_condition_id(row.cfg) << ","
            << structural_condition_display(row.cfg) << ","
            << row.cfg.variant << "," << row.cfg.size << "," << row.cfg.seed << ","
            << row.cfg.gcn_layers << "," << row.cfg.similarity << "," << influence_topology(row.cfg) << ","
            << structural_condition(row.cfg) << "," << row.cfg.social_graph_mode << "," << row.cfg.social_k << ","
            << row.cfg.social_rewire_prob << "," << row.cfg.residential_weight << "," << row.cfg.social_weight << ","
            << (row.cfg.use_economic_constraint ? 1 : 0) << "," << row.cfg.wealth_mode << "," << row.cfg.wealth_mean << ","
            << row.cfg.wealth_std << "," << row.cfg.neighborhood_cost_mode << "," << row.cfg.affordability_margin << ","
            << row.cfg.baseline_move_policy << "," << row.cfg.empty_neighbor_satisfaction_mode << ","
            << row.cfg.empty_target_acceptability_mode << "," << row.cfg.empty_fraction << "," << row.cfg.seed_set << ","
            << row.cfg.stop_policy << "," << row.cfg.steps << ","
            << row.cfg.convergence_window << "," << row.cfg.convergence_min_steps << ","
            << row.cfg.convergence_move_rate_threshold << "," << row.cfg.convergence_blocked_rate_range_threshold << ","
            << row.cfg.convergence_entropy_range_threshold << "," << row.cfg.convergence_drift_range_threshold << ","
            << row.cfg.convergence_jammed_blocked_rate_threshold << ","
            << species_names[g] << "," << row.clusters.num_clusters[g] << "," << sizes.str();
        out_rows.push_back(out.str());
    }
    return out_rows;
}

void write_single_row_csv(const fs::path& path, const std::string& header, const std::string& row) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << header;
    out << row << "\n";
}

void write_multi_row_csv(const fs::path& path, const std::string& header, const std::vector<std::string>& rows) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << header;
    for (const auto& row : rows) {
        out << row << "\n";
    }
}

std::vector<fs::path> collect_unique_csv_rows(const std::vector<fs::path>& row_dirs) {
    std::map<std::string, fs::path> selected;
    for (const auto& row_dir : row_dirs) {
        if (!fs::exists(row_dir)) continue;
        for (const auto& entry : fs::directory_iterator(row_dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".csv") continue;
            const std::string key = entry.path().filename().string();
            if (!selected.count(key)) {
                selected[key] = entry.path();
            }
        }
    }
    std::vector<fs::path> files;
    for (const auto& [_, path] : selected) files.push_back(path);
    std::sort(files.begin(), files.end());
    return files;
}

void rebuild_csv_from_row_dirs(const std::vector<fs::path>& row_dirs, const fs::path& out_path) {
    const auto files = collect_unique_csv_rows(row_dirs);
    if (files.empty()) return;

    fs::create_directories(out_path.parent_path());
    std::ofstream out(out_path);
    bool wrote_header = false;
    for (const auto& file : files) {
        std::ifstream in(file);
        std::string line;
        if (!std::getline(in, line)) continue;
        if (!wrote_header) {
            out << line << "\n";
            wrote_header = true;
        }
        while (std::getline(in, line)) {
            if (!line.empty()) out << line << "\n";
        }
    }
}

std::vector<fs::path> structural_run_row_dirs(const fs::path& out_dir) {
    return {out_dir / "rr", out_dir / "run_rows", out_dir / "final_run_rows"};
}

std::vector<fs::path> structural_cluster_row_dirs(const fs::path& out_dir) {
    return {out_dir / "cr", out_dir / "cluster_rows", out_dir / "final_cluster_rows"};
}

std::vector<fs::path> structural_cluster_dist_row_dirs(const fs::path& out_dir) {
    return {out_dir / "dr", out_dir / "cluster_dist_rows", out_dir / "final_cluster_distribution_rows"};
}

bool row_exists_in_any_dir(const std::vector<fs::path>& row_dirs, const std::string& filename) {
    for (const auto& row_dir : row_dirs) {
        if (fs::exists(row_dir / filename)) return true;
    }
    return false;
}

void rebuild_structural_summary_outputs(const fs::path& out_dir) {
    rebuild_csv_from_row_dirs(structural_run_row_dirs(out_dir), out_dir / "final_runs.csv");
    rebuild_csv_from_row_dirs(structural_cluster_row_dirs(out_dir), out_dir / "final_clusters.csv");
    rebuild_csv_from_row_dirs(structural_cluster_dist_row_dirs(out_dir), out_dir / "final_cluster_distributions.csv");
}

bool structural_run_is_complete(const fs::path& out_dir, const SimConfig& cfg) {
    const std::string run_tag = fmt_structural_tag(cfg);
    return fs::exists(out_dir / "metrics" / (run_tag + ".csv")) &&
           row_exists_in_any_dir(structural_run_row_dirs(out_dir), run_tag + ".csv") &&
           row_exists_in_any_dir(structural_cluster_row_dirs(out_dir), run_tag + ".csv") &&
           row_exists_in_any_dir(structural_cluster_dist_row_dirs(out_dir), run_tag + ".csv");
}

int cell_px_for(int size) {
    if (size <= 40) return 4;
    if (size <= 100) return 2;
    return 1;
}

FinalRow run_one(const fs::path& out_dir, const SimConfig& cfg_in, bool structural_mode) {
    SimConfig cfg = cfg_in;
    const auto run_tag = structural_mode ? fmt_structural_tag(cfg) : fmt_legacy_tag(cfg);
    cfg.decision_log_run_tag = run_tag;
    if (cfg.decision_log_condition.empty()) {
        cfg.decision_log_condition = structural_mode ? structural_condition_display(cfg) : cfg.variant;
    }
    PaperSimulator sim(cfg);
    std::vector<FrameSnapshot> frames;
    const auto metrics = sim.run(frames);

    if (structural_mode) {
        write_structural_metrics_csv(out_dir / "metrics" / (run_tag + ".csv"), cfg, run_tag, metrics);
    } else {
        write_legacy_metrics_csv(out_dir / "metrics" / (run_tag + ".csv"), metrics);
    }

    if (!frames.empty()) {
        std::vector<int> picks{0, static_cast<int>(frames.size() / 2), static_cast<int>(frames.size() - 1)};
        for (int idx : picks) {
            write_frame_svg(out_dir / "frames" / (run_tag + "_step" + std::to_string(frames[idx].step) + ".svg"),
                            frames[idx].frame, cfg.size, cell_px_for(cfg.size));
        }
    }

    auto final_metrics = sim.compute_final_metrics();
    if (!metrics.empty()) {
        double blocked_sum = 0.0;
        for (const auto& row : metrics) blocked_sum += row.blocked_move_rate;
        final_metrics.blocked_move_burden = blocked_sum / static_cast<double>(metrics.size());
        final_metrics.stopping_step = metrics.back().step;
        final_metrics.max_steps = cfg.steps;
        final_metrics.first_convergence_step = sim.first_convergence_step(metrics);
        final_metrics.converged_flag = final_metrics.first_convergence_step > 0 ? 1 : 0;
        const auto recent = sim.summarize_recent_window(metrics);
        final_metrics.recent_window_used = recent.window_used;
        final_metrics.recent_move_rate_mean = recent.move_rate_mean;
        final_metrics.recent_move_rate_max = recent.move_rate_max;
        final_metrics.recent_blocked_move_rate_mean = recent.blocked_move_rate_mean;
        final_metrics.recent_blocked_move_rate_range = recent.blocked_move_rate_range;
        final_metrics.recent_entropy_range = recent.entropy_range;
        final_metrics.recent_entropy_delta = recent.entropy_delta;
        final_metrics.recent_drift_range = recent.drift_range;
        if (cfg.stop_policy == "convergence") {
            const auto stop_status = sim.convergence_status_at(metrics, metrics.size());
            final_metrics.stop_reason = stop_status.reached ? stop_status.reason : "max_steps";
        }
    }

    FinalRow final_row{cfg, metrics.back(), sim.compute_final_clusters(), final_metrics, run_tag};
    if (structural_mode) {
        write_single_row_csv(out_dir / "rr" / (run_tag + ".csv"), structural_final_runs_header(),
                             structural_final_runs_row(final_row));
        write_single_row_csv(out_dir / "cr" / (run_tag + ".csv"), structural_cluster_summary_header(),
                             structural_cluster_summary_row(final_row));
        write_multi_row_csv(out_dir / "dr" / (run_tag + ".csv"),
                            structural_cluster_distribution_header(), structural_cluster_distribution_rows(final_row));
    }

    return final_row;
}

void write_legacy_summary_outputs(const fs::path& out_dir, const std::vector<FinalRow>& rows) {
    std::ofstream final_table(out_dir / "table_sizes_20_to_200.csv");
    final_table << "variant,size,seed,layers,similarity,step,moves,tau,entropy,gini,drift\n";
    final_table << std::fixed << std::setprecision(6);
    for (const auto& row : rows) {
        final_table << row.cfg.variant << "," << row.cfg.size << "," << row.cfg.seed << "," << row.cfg.gcn_layers << ","
                    << row.cfg.similarity << "," << row.m.step << "," << row.m.moves << "," << row.m.tau << ","
                    << row.m.entropy << "," << row.m.gini << "," << row.m.drift << "\n";
    }

    std::ofstream cluster_sum(out_dir / "final_clusters.csv");
    cluster_sum << "variant,size,seed,layers,similarity,total_clusters,num_clusters_red,num_clusters_green,num_clusters_blue,"
                   "largest_red,largest_green,largest_blue,total_red,total_green,total_blue,frac_largest_red,frac_largest_green,"
                   "frac_largest_blue\n";
    cluster_sum << std::fixed << std::setprecision(6);
    for (const auto& row : rows) {
        cluster_sum << row.cfg.variant << "," << row.cfg.size << "," << row.cfg.seed << "," << row.cfg.gcn_layers << ","
                    << row.cfg.similarity << "," << row.clusters.total_clusters << ","
                    << row.clusters.num_clusters[0] << "," << row.clusters.num_clusters[1] << "," << row.clusters.num_clusters[2] << ","
                    << row.clusters.largest_cluster[0] << "," << row.clusters.largest_cluster[1] << "," << row.clusters.largest_cluster[2] << ","
                    << row.clusters.total_cells[0] << "," << row.clusters.total_cells[1] << "," << row.clusters.total_cells[2] << ","
                    << row.clusters.largest_cluster_fraction[0] << "," << row.clusters.largest_cluster_fraction[1] << ","
                    << row.clusters.largest_cluster_fraction[2] << "\n";
    }

    std::ofstream cluster_dist(out_dir / "final_cluster_distributions.csv");
    cluster_dist << "variant,size,seed,layers,similarity,species,num_clusters,cluster_sizes\n";
    const std::array<std::string, 3> species_names{"red", "green", "blue"};
    for (const auto& row : rows) {
        for (int g = 0; g < 3; ++g) {
            std::ostringstream sizes;
            for (size_t idx = 0; idx < row.clusters.cluster_sizes[g].size(); ++idx) {
                if (idx) sizes << ";";
                sizes << row.clusters.cluster_sizes[g][idx];
            }
            cluster_dist << row.cfg.variant << "," << row.cfg.size << "," << row.cfg.seed << "," << row.cfg.gcn_layers << ","
                         << row.cfg.similarity << "," << species_names[g] << "," << row.clusters.num_clusters[g] << ","
                         << sizes.str() << "\n";
        }
    }
}

void write_structural_summary_outputs(const fs::path& out_dir, const std::vector<FinalRow>& rows) {
    (void)rows;
    rebuild_structural_summary_outputs(out_dir);
}

std::vector<int> build_sizes(int min_size, int max_size, int step_size) {
    std::vector<int> sizes;
    for (int size = min_size; size <= max_size; size += step_size) sizes.push_back(size);
    return sizes;
}

std::vector<int> parse_int_list_csv(const std::string& text) {
    std::vector<int> values;
    std::stringstream ss(text);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (!token.empty()) values.push_back(std::stoi(token));
    }
    return values;
}

void prepare_structural_output_dirs(const fs::path& out_dir) {
    fs::create_directories(out_dir / "metrics");
    fs::create_directories(out_dir / "frames");
    fs::create_directories(out_dir / "rr");
    fs::create_directories(out_dir / "cr");
    fs::create_directories(out_dir / "dr");
}

std::vector<int> g_seed_override;

void write_seed_manifest(const fs::path& out_dir, const std::string& seed_set) {
    fs::create_directories(out_dir);
    std::ofstream out(out_dir / "seed_manifest.csv");
    out << "seed_set,seed_index,seed\n";
    auto seeds = structural_seeds_for(seed_set);
    if (!g_seed_override.empty()) seeds = g_seed_override;
    for (std::size_t idx = 0; idx < seeds.size(); ++idx) {
        out << seed_set << "," << idx << "," << seeds[idx] << "\n";
    }
}

void print_job_grid_summary(const std::string& label, const JobGridResult& result) {
    std::cout << label << ": executed=" << result.executed << ", skipped_existing=" << result.skipped_existing
              << ", newly_completed=" << result.rows.size() << "\n";
}

struct DecisionLoggingCliOptions {
    bool enabled = false;
    std::string dir = "outputs_ai/decision_logs/structural";
    int candidate_sample_size = 32;
};

DecisionLoggingCliOptions g_decision_logging;

struct SnapshotLoggingCliOptions {
    bool enabled = false;
    std::string dir = "outputs_ai/diagnostics/structural_snapshot_equivalence/snapshots";
    int max_steps = -1;
    int max_decisions = -1;
    std::string format = "csv";
    bool stop_after_limit = false;
};

SnapshotLoggingCliOptions g_snapshot_logging;

bool g_record_frames = true;

JobGridResult run_job_grid(const fs::path& out_dir, const std::vector<SimConfig>& jobs, int workers, bool structural_mode) {
    JobGridResult result;
    std::vector<std::future<FinalRow>> running;
    size_t idx = 0;
    while (idx < jobs.size() || !running.empty()) {
        while (idx < jobs.size() && running.size() < static_cast<size_t>(std::max(1, workers))) {
            SimConfig cfg = jobs[idx++];
            if (g_decision_logging.enabled) {
                cfg.log_decisions = true;
                cfg.decision_log_dir = g_decision_logging.dir;
                cfg.candidate_sample_size = g_decision_logging.candidate_sample_size;
            }
            if (g_snapshot_logging.enabled) {
                cfg.log_pre_decision_snapshots = true;
                cfg.snapshot_log_dir = g_snapshot_logging.dir;
                cfg.snapshot_max_steps = g_snapshot_logging.max_steps;
                cfg.snapshot_max_decisions = g_snapshot_logging.max_decisions;
                cfg.snapshot_format = g_snapshot_logging.format;
                cfg.snapshot_stop_after_limit = g_snapshot_logging.stop_after_limit;
            }
            cfg.record_frames = g_record_frames;
            if (structural_mode && !g_decision_logging.enabled && !g_snapshot_logging.enabled && structural_run_is_complete(out_dir, cfg)) {
                ++result.skipped_existing;
                continue;
            }
            ++result.executed;
            running.push_back(std::async(std::launch::async, [out_dir, cfg, structural_mode]() { return run_one(out_dir, cfg, structural_mode); }));
        }
        for (size_t i = 0; i < running.size();) {
            if (running[i].wait_for(std::chrono::milliseconds(10)) == std::future_status::ready) {
                result.rows.push_back(running[i].get());
                running.erase(running.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    return result;
}

std::vector<int> legacy_structural_seeds() {
    return {11, 42, 20, 17, 22, 605, 70};
}

std::vector<int> revised_structural_seeds() {
    return {11, 17, 20, 22, 42, 70, 605, 101, 131, 151, 181, 211, 241, 271, 307,
            347, 389, 431, 463, 509, 557, 601, 647, 701, 761, 809, 863, 911, 977, 1031};
}

std::vector<int> structural_seeds_for(const std::string& seed_set) {
    if (seed_set == "legacy7") return legacy_structural_seeds();
    if (seed_set == "revised30") return revised_structural_seeds();
    throw std::runtime_error("Unsupported seed_set: " + seed_set);
}

std::vector<int> selected_seeds_or(const std::vector<int>& default_seeds) {
    return g_seed_override.empty() ? default_seeds : g_seed_override;
}

std::vector<double> affordability_margin_sensitivity_values() {
    return {0.0, 0.1, 0.2};
}

std::vector<double> vacancy_sensitivity_values() {
    return {0.15, 0.22, 0.30};
}

std::vector<std::string> empty_neighbor_mode_sensitivity_values() {
    return {"perfect", "neutral", "zero"};
}

void apply_legacy_fixed_defaults(SimConfig& cfg) {
    cfg.stop_policy = "fixed";
    cfg.convergence_window = kRevisedStructuralConvergenceWindow;
    cfg.convergence_min_steps = kRevisedStructuralConvergenceMinSteps;
    cfg.convergence_move_rate_threshold = -1.0;
    cfg.convergence_blocked_rate_range_threshold = -1.0;
    cfg.convergence_entropy_range_threshold = -1.0;
    cfg.convergence_drift_range_threshold = -1.0;
    cfg.convergence_jammed_blocked_rate_threshold = kRevisedStructuralJammedBlockedRateThreshold;
}

void apply_revised_convergence_defaults(SimConfig& cfg, int max_steps = kRevisedStructuralMaxSteps) {
    cfg.stop_policy = "convergence";
    cfg.steps = max_steps;
    cfg.convergence_window = kRevisedStructuralConvergenceWindow;
    cfg.convergence_min_steps = kRevisedStructuralConvergenceMinSteps;
    cfg.convergence_move_rate_threshold = kRevisedStructuralConvergenceMoveRateThreshold;
    cfg.convergence_blocked_rate_range_threshold = kRevisedStructuralConvergenceBlockedRateRangeThreshold;
    cfg.convergence_entropy_range_threshold = -1.0;
    cfg.convergence_drift_range_threshold = -1.0;
    cfg.convergence_jammed_blocked_rate_threshold = kRevisedStructuralJammedBlockedRateThreshold;
}

void apply_revised_long_horizon_defaults(SimConfig& cfg, int max_steps = kRevisedStructuralLongHorizonSteps) {
    cfg.stop_policy = "fixed";
    cfg.steps = max_steps;
    cfg.convergence_window = kRevisedStructuralConvergenceWindow;
    cfg.convergence_min_steps = kRevisedStructuralConvergenceMinSteps;
    cfg.convergence_move_rate_threshold = kRevisedStructuralConvergenceMoveRateThreshold;
    cfg.convergence_blocked_rate_range_threshold = kRevisedStructuralConvergenceBlockedRateRangeThreshold;
    cfg.convergence_entropy_range_threshold = -1.0;
    cfg.convergence_drift_range_threshold = -1.0;
    cfg.convergence_jammed_blocked_rate_threshold = kRevisedStructuralJammedBlockedRateThreshold;
}

void apply_revised_strict_baseline_defaults(SimConfig& cfg) {
    if (cfg.variant == "baseline") {
        cfg.baseline_move_policy = "strict_acceptable_only";
    }
}

void apply_empty_neighbor_modes(SimConfig& cfg, const std::string& satisfaction_mode,
                                const std::string& target_mode) {
    cfg.empty_neighbor_satisfaction_mode = satisfaction_mode;
    cfg.empty_target_acceptability_mode = target_mode;
}

SimConfig make_structural_common_config(int size, int seed, int steps, const std::string& study_scope,
                                    const std::string& seed_set = "legacy7") {
    SimConfig cfg;
    cfg.size = size;
    cfg.seed = seed;
    cfg.steps = steps;
    cfg.empty_fraction = kDefaultStructuralVacancyFraction;
    cfg.social_k = 4;
    cfg.social_rewire_prob = 0.15;
    cfg.residential_weight = 1.0;
    cfg.social_weight = 0.0;
    cfg.rebuild_social_graph_each_step = false;
    cfg.use_economic_constraint = false;
    cfg.wealth_mode = "normal";
    cfg.wealth_mean = 1.0;
    cfg.wealth_std = 0.25;
    cfg.neighborhood_cost_mode = "local_mean_wealth";
    cfg.affordability_margin = 0.0;
    cfg.study_scope = study_scope;
    cfg.seed_set = seed_set;
    apply_legacy_fixed_defaults(cfg);
    return cfg;
}

SimConfig make_structural_baseline_config(int size, int seed, bool econ, int steps, const std::string& study_scope,
                                      const std::string& seed_set = "legacy7") {
    SimConfig cfg = make_structural_common_config(size, seed, steps, study_scope, seed_set);
    cfg.variant = "baseline";
    cfg.gcn_layers = 1;
    cfg.similarity = "cosine";
    cfg.social_graph_mode = "none";
    cfg.social_weight = 0.0;
    cfg.use_economic_constraint = econ;
    return cfg;
}

SimConfig make_structural_latent_config(int size, int seed, const std::string& variant, int layer, const std::string& social_mode,
                                    bool econ, int steps, const std::string& study_scope,
                                    const std::string& seed_set = "legacy7") {
    SimConfig cfg = make_structural_common_config(size, seed, steps, study_scope, seed_set);
    cfg.variant = variant;
    cfg.gcn_layers = layer;
    cfg.similarity = "hybrid";
    cfg.social_graph_mode = social_mode;
    cfg.social_weight = social_mode == "none" ? 0.0 : 0.5;
    cfg.use_economic_constraint = econ;
    return cfg;
}

std::vector<SimConfig> build_structural_core_jobs(int min_size, int max_size, int step_size) {
    std::vector<SimConfig> jobs;
    const std::vector<int> sizes = build_sizes(min_size, max_size, step_size);
    const std::vector<int> seeds = selected_seeds_or(structural_seeds_for("legacy7"));

    for (int size : sizes) {
        for (int seed : seeds) {
            for (bool econ : {false, true}) {
                jobs.push_back(make_structural_baseline_config(size, seed, econ, kCoreStructuralSteps, "core", "legacy7"));
                jobs.push_back(make_structural_latent_config(size, seed, "with_influencer", 1, "none", econ, kCoreStructuralSteps,
                                                         "core", "legacy7"));
            }
        }
    }
    return jobs;
}

std::vector<SimConfig> build_structural_robustness_jobs(int min_size, int max_size, int step_size, bool include_random_robustness) {
    std::vector<SimConfig> jobs;
    const std::vector<int> sizes = build_sizes(min_size, max_size, step_size);
    const std::vector<int> seeds = selected_seeds_or(structural_seeds_for("legacy7"));
    const std::vector<std::string> learned_variants{"without_influencer", "with_influencer"};
    const std::vector<std::string> primary_modes{"none", "small_world"};

    for (int size : sizes) {
        const int steps = legacy_steps_for_size(size);
        for (int seed : seeds) {
            for (const auto& variant : learned_variants) {
                for (int layer : {1, 2, 3}) {
                    for (const auto& social_mode : primary_modes) {
                        for (bool econ : {false, true}) {
                            jobs.push_back(
                                make_structural_latent_config(size, seed, variant, layer, social_mode, econ, steps, "robustness",
                                                          "legacy7"));
                        }
                    }
                    if (include_random_robustness) {
                        for (bool econ : {false, true}) {
                            jobs.push_back(
                                make_structural_latent_config(size, seed, variant, layer, "random", econ, steps, "robustness",
                                                          "legacy7"));
                        }
                    }
                }
            }
            for (bool econ : {false, true}) {
                jobs.push_back(make_structural_baseline_config(size, seed, econ, steps, "robustness", "legacy7"));
            }
        }
    }
    return jobs;
}

void append_revised_core_condition_jobs(std::vector<SimConfig>& jobs, const std::vector<int>& sizes, const std::vector<int>& seeds,
                                        const std::string& study_scope, double affordability_margin, double empty_fraction,
                                        bool use_convergence_stop, bool strict_baseline = false,
                                        const std::string& empty_satisfaction_mode = "perfect",
                                        const std::string& empty_target_mode = "perfect") {
    for (int size : sizes) {
        for (int seed : seeds) {
            for (bool econ : {false, true}) {
                SimConfig baseline =
                    make_structural_baseline_config(size, seed, econ, kRevisedStructuralMaxSteps, study_scope, "revised30");
                SimConfig latent = make_structural_latent_config(size, seed, "with_influencer", 1, "none", econ,
                                                             kRevisedStructuralMaxSteps, study_scope, "revised30");
                baseline.affordability_margin = affordability_margin;
                latent.affordability_margin = affordability_margin;
                baseline.empty_fraction = empty_fraction;
                latent.empty_fraction = empty_fraction;
                apply_empty_neighbor_modes(baseline, empty_satisfaction_mode, empty_target_mode);
                apply_empty_neighbor_modes(latent, empty_satisfaction_mode, empty_target_mode);
                if (use_convergence_stop) {
                    apply_revised_convergence_defaults(baseline);
                    apply_revised_convergence_defaults(latent);
                } else {
                    apply_revised_long_horizon_defaults(baseline);
                    apply_revised_long_horizon_defaults(latent);
                }
                if (strict_baseline) {
                    apply_revised_strict_baseline_defaults(baseline);
                }
                jobs.push_back(baseline);
                jobs.push_back(latent);
            }
        }
    }
}

std::vector<SimConfig> build_structural_core_revised_jobs(int min_size, int max_size, int step_size) {
    std::vector<SimConfig> jobs;
    append_revised_core_condition_jobs(jobs, build_sizes(min_size, max_size, step_size), selected_seeds_or(structural_seeds_for("revised30")),
                                       "revised_core", 0.0, kDefaultStructuralVacancyFraction, true);
    return jobs;
}

std::vector<SimConfig> build_structural_core_revised_strict_jobs(int min_size, int max_size, int step_size,
                                                             double affordability_margin = std::numeric_limits<double>::quiet_NaN(),
                                                             double empty_fraction = std::numeric_limits<double>::quiet_NaN()) {
    std::vector<SimConfig> jobs;
    const double margin = std::isfinite(affordability_margin) ? affordability_margin : 0.0;
    const double vacancy = std::isfinite(empty_fraction) ? empty_fraction : kDefaultStructuralVacancyFraction;
    append_revised_core_condition_jobs(jobs, build_sizes(min_size, max_size, step_size), selected_seeds_or(structural_seeds_for("revised30")),
                                       "revised_core_strict", margin, vacancy, true, true);
    return jobs;
}

std::vector<SimConfig> build_structural_longhorizon_jobs(int min_size, int max_size, int step_size) {
    std::vector<SimConfig> jobs;
    append_revised_core_condition_jobs(jobs, build_sizes(min_size, max_size, step_size), selected_seeds_or(structural_seeds_for("revised30")),
                                       "longhorizon", 0.0, kDefaultStructuralVacancyFraction, false);
    return jobs;
}

std::vector<SimConfig> build_structural_affordability_sensitivity_jobs(int min_size, int max_size, int step_size) {
    std::vector<SimConfig> jobs;
    const std::vector<int> sizes = build_sizes(min_size, max_size, step_size);
    const std::vector<int> seeds = selected_seeds_or(structural_seeds_for("revised30"));
    for (double affordability_margin : affordability_margin_sensitivity_values()) {
        append_revised_core_condition_jobs(jobs, sizes, seeds, "affordability_sensitivity", affordability_margin,
                                           kDefaultStructuralVacancyFraction, true);
    }
    return jobs;
}

std::vector<SimConfig> build_structural_vacancy_sensitivity_jobs(int min_size, int max_size, int step_size) {
    std::vector<SimConfig> jobs;
    const std::vector<int> sizes = build_sizes(min_size, max_size, step_size);
    const std::vector<int> seeds = selected_seeds_or(structural_seeds_for("revised30"));
    for (double vacancy_fraction : vacancy_sensitivity_values()) {
        append_revised_core_condition_jobs(jobs, sizes, seeds, "vacancy_sensitivity", 0.0, vacancy_fraction, true);
    }
    return jobs;
}

std::vector<SimConfig> build_structural_empty_neighbor_sensitivity_jobs(int min_size, int max_size, int step_size) {
    std::vector<SimConfig> jobs;
    const std::vector<int> sizes = build_sizes(min_size, max_size, step_size);
    const std::vector<int> seeds = selected_seeds_or(structural_seeds_for("revised30"));
    for (const auto& mode : empty_neighbor_mode_sensitivity_values()) {
        append_revised_core_condition_jobs(jobs, sizes, seeds, "empty_neighbor_sensitivity", 0.0,
                                           kDefaultStructuralVacancyFraction, true, true, mode, mode);
    }
    return jobs;
}

void run_experiments(int workers, int min_size = 20, int max_size = 200, int step_size = 20) {
    fs::path out_dir = "outputs/size_sweep";
    fs::create_directories(out_dir / "metrics");
    fs::create_directories(out_dir / "frames");

    std::vector<SimConfig> jobs;
    const std::vector<int> sizes = build_sizes(min_size, max_size, step_size);
    const std::vector<std::string> variants{"baseline", "without_influencer", "with_influencer"};
    const std::vector<int> seeds = selected_seeds_or(std::vector<int>{11, 42, 20, 17, 22, 605, 70});
    for (int size : sizes) {
        for (int seed : seeds) {
            for (const auto& variant : variants) {
                const std::vector<int> layers = variant == "baseline" ? std::vector<int>{1} : std::vector<int>{1, 2, 3};
                for (int layer : layers) {
                    SimConfig cfg;
                    cfg.size = size;
                    cfg.seed = seed;
                    cfg.variant = variant;
                    cfg.gcn_layers = layer;
                    cfg.similarity = variant == "baseline" ? "cosine" : "hybrid";
                    cfg.steps = legacy_steps_for_size(size);
                    jobs.push_back(cfg);
                }
            }
        }
    }

    const auto result = run_job_grid(out_dir, jobs, workers, false);
    write_legacy_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("legacy_size_sweep", result);
}

void run_structural_core_experiments(int workers, int min_size = 20, int max_size = 140, int step_size = 20) {
    fs::path out_dir = "outputs/structural/core";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "legacy7");

    const auto result = run_job_grid(out_dir, build_structural_core_jobs(min_size, max_size, step_size), workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_core_legacy", result);
}

void run_structural_robustness_experiments(int workers, int min_size = 20, int max_size = 140, int step_size = 20,
                                       bool include_random_robustness = false) {
    fs::path out_dir = "outputs/structural/robustness";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "legacy7");

    const auto result =
        run_job_grid(out_dir, build_structural_robustness_jobs(min_size, max_size, step_size, include_random_robustness),
                     workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_robustness_legacy", result);
}

void run_structural_core_revised_experiments(int workers, int min_size = 20, int max_size = 100, int step_size = 20) {
    fs::path out_dir = "outputs/structural/revised_core";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "revised30");

    const auto result = run_job_grid(out_dir, build_structural_core_revised_jobs(min_size, max_size, step_size), workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_core_revised", result);
}

void run_structural_core_revised_strict_experiments(int workers, int min_size = 20, int max_size = 140, int step_size = 20,
                                                double affordability_margin = std::numeric_limits<double>::quiet_NaN(),
                                                double empty_fraction = std::numeric_limits<double>::quiet_NaN()) {
    fs::path out_dir = "outputs/structural/revised_core_strict";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "revised30");

    const auto result =
        run_job_grid(out_dir, build_structural_core_revised_strict_jobs(min_size, max_size, step_size, affordability_margin, empty_fraction),
                     workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_core_revised_strict", result);
}

void run_structural_affordability_sensitivity_experiments(int workers, int min_size = 20, int max_size = 100, int step_size = 20) {
    fs::path out_dir = "outputs/structural/affordability_sensitivity";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "revised30");

    const auto result =
        run_job_grid(out_dir, build_structural_affordability_sensitivity_jobs(min_size, max_size, step_size), workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_affordability_sensitivity", result);
}

void run_structural_vacancy_sensitivity_experiments(int workers, int min_size = 20, int max_size = 100, int step_size = 20) {
    fs::path out_dir = "outputs/structural/vacancy_sensitivity";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "revised30");

    const auto result =
        run_job_grid(out_dir, build_structural_vacancy_sensitivity_jobs(min_size, max_size, step_size), workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_vacancy_sensitivity", result);
}

void run_structural_longhorizon_experiments(int workers, int min_size = 20, int max_size = 100, int step_size = 20) {
    fs::path out_dir = "outputs/structural/longhorizon";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "revised30");

    const auto result = run_job_grid(out_dir, build_structural_longhorizon_jobs(min_size, max_size, step_size), workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_longhorizon", result);
}

void run_structural_empty_neighbor_sensitivity_experiments(int workers, int min_size = 20, int max_size = 100,
                                                       int step_size = 20) {
    fs::path out_dir = "outputs/structural/empty_neighbor_sensitivity";
    prepare_structural_output_dirs(out_dir);
    write_seed_manifest(out_dir, "revised30");

    const auto result =
        run_job_grid(out_dir, build_structural_empty_neighbor_sensitivity_jobs(min_size, max_size, step_size), workers, true);
    write_structural_summary_outputs(out_dir, result.rows);
    print_job_grid_summary("structural_empty_neighbor_sensitivity", result);
}

void summarize() {
    fs::path src = "outputs/size_sweep/table_sizes_20_to_200.csv";
    fs::path dst = "outputs/size_sweep/table_summary_by_size_variant.csv";
    std::ifstream in(src);
    std::string line;
    std::getline(in, line);

    struct Agg {
        double moves = 0.0;
        double tau = 0.0;
        double entropy = 0.0;
        double gini = 0.0;
        double drift = 0.0;
        int n = 0;
    };

    std::map<std::pair<std::string, int>, Agg> agg;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) cols.push_back(tok);
        if (cols.size() < 11) continue;
        auto& a = agg[{cols[0], std::stoi(cols[1])}];
        a.moves += std::stod(cols[6]);
        a.tau += std::stod(cols[7]);
        a.entropy += std::stod(cols[8]);
        a.gini += std::stod(cols[9]);
        a.drift += std::stod(cols[10]);
        a.n += 1;
    }

    std::ofstream out(dst);
    out << "variant,size,avg_moves,avg_tau,avg_entropy,avg_gini,avg_drift\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& kv : agg) {
        const auto& a = kv.second;
        out << kv.first.first << "," << kv.first.second << "," << a.moves / a.n << "," << a.tau / a.n << ","
            << a.entropy / a.n << "," << a.gini / a.n << "," << a.drift / a.n << "\n";
    }
}

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "run";
    const bool is_run_command =
        cmd == "run" || cmd == "run_structural" || cmd == "run_structural_core" || cmd == "run_structural_robustness" ||
        cmd == "run_structural_core_revised" || cmd == "run_structural_core_revised_strict" ||
        cmd == "run_structural_affordability_sensitivity" || cmd == "run_structural_vacancy_sensitivity" ||
        cmd == "run_structural_longhorizon" || cmd == "run_structural_empty_neighbor_sensitivity";
    if (is_run_command) {
        int workers = 4;
        int min_size = 20;
        int max_size = 140;
        if (cmd == "run") {
            max_size = 200;
        } else if (cmd == "run_structural_core_revised" || cmd == "run_structural_affordability_sensitivity" ||
                   cmd == "run_structural_vacancy_sensitivity" || cmd == "run_structural_longhorizon" ||
                   cmd == "run_structural_empty_neighbor_sensitivity") {
            max_size = 100;
        }
        int step_size = 20;
        bool include_random_robustness = false;
        bool log_decisions = false;
        std::string decision_log_dir = "outputs_ai/decision_logs/structural";
        int candidate_sample_size = 32;
        bool log_pre_decision_snapshots = false;
        std::string snapshot_log_dir = "outputs_ai/diagnostics/structural_snapshot_equivalence/snapshots";
        int snapshot_max_steps = -1;
        int snapshot_max_decisions = -1;
        std::string snapshot_format = "csv";
        bool snapshot_stop_after_limit = false;
        bool record_frames = true;
        double affordability_margin_override = std::numeric_limits<double>::quiet_NaN();
        double vacancy_fraction_override = std::numeric_limits<double>::quiet_NaN();
        std::vector<int> selected_seeds;
        for (int i = 2; i < argc - 1; ++i) {
            const std::string arg = argv[i];
            if (arg == "--workers") workers = std::stoi(argv[i + 1]);
            if (arg == "--min-size") min_size = std::stoi(argv[i + 1]);
            if (arg == "--max-size") max_size = std::stoi(argv[i + 1]);
            if (arg == "--step-size") step_size = std::stoi(argv[i + 1]);
            if (arg == "--include-random-robustness") include_random_robustness = std::stoi(argv[i + 1]) != 0;
            if (arg == "--decision-log-dir" || arg == "--decision_log_dir") decision_log_dir = argv[i + 1];
            if (arg == "--seeds" || arg == "--seed-list" || arg == "--seed_list") selected_seeds = parse_int_list_csv(argv[i + 1]);
            if (arg == "--candidate-sample-size" || arg == "--candidate_sample_size") {
                candidate_sample_size = std::stoi(argv[i + 1]);
            }
            if (arg == "--snapshot-log-dir" || arg == "--snapshot_log_dir") snapshot_log_dir = argv[i + 1];
            if (arg == "--snapshot-max-steps" || arg == "--snapshot_max_steps") {
                snapshot_max_steps = std::stoi(argv[i + 1]);
            }
            if (arg == "--snapshot-max-decisions" || arg == "--snapshot_max_decisions") {
                snapshot_max_decisions = std::stoi(argv[i + 1]);
            }
            if (arg == "--snapshot-format" || arg == "--snapshot_format") snapshot_format = argv[i + 1];
            if (arg == "--affordability-margin" || arg == "--affordability_margin") {
                affordability_margin_override = std::stod(argv[i + 1]);
            }
            if (arg == "--vacancy-fraction" || arg == "--vacancy_fraction" || arg == "--empty-fraction" ||
                arg == "--empty_fraction") {
                vacancy_fraction_override = std::stod(argv[i + 1]);
            }
        }
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--log-decisions" || arg == "--log_decisions") log_decisions = true;
            if (arg == "--log-pre-decision-snapshots" || arg == "--log_pre_decision_snapshots") {
                log_pre_decision_snapshots = true;
            }
            if (arg == "--snapshot-stop-after-limit" || arg == "--snapshot_stop_after_limit") {
                snapshot_stop_after_limit = true;
            }
            if (arg == "--no-frames" || arg == "--no_frames" || arg == "--summary-only" || arg == "--summary_only") {
                record_frames = false;
            }
        }
        g_decision_logging.enabled = log_decisions;
        g_decision_logging.dir = decision_log_dir;
        g_decision_logging.candidate_sample_size = candidate_sample_size;
        g_snapshot_logging.enabled = log_pre_decision_snapshots;
        g_snapshot_logging.dir = snapshot_log_dir;
        g_snapshot_logging.max_steps = snapshot_max_steps;
        g_snapshot_logging.max_decisions = snapshot_max_decisions;
        g_snapshot_logging.format = snapshot_format;
        g_snapshot_logging.stop_after_limit = snapshot_stop_after_limit;
        g_record_frames = record_frames;
        g_seed_override = selected_seeds;
        if (cmd == "run") run_experiments(workers, min_size, max_size, step_size);
        if (cmd == "run_structural" || cmd == "run_structural_core") {
            run_structural_core_experiments(workers, min_size, max_size, step_size);
        }
        if (cmd == "run_structural_robustness") {
            run_structural_robustness_experiments(workers, min_size, max_size, step_size, include_random_robustness);
        }
        if (cmd == "run_structural_core_revised") {
            run_structural_core_revised_experiments(workers, min_size, max_size, step_size);
        }
        if (cmd == "run_structural_core_revised_strict") {
            run_structural_core_revised_strict_experiments(workers, min_size, max_size, step_size,
                                                       affordability_margin_override, vacancy_fraction_override);
        }
        if (cmd == "run_structural_affordability_sensitivity") {
            run_structural_affordability_sensitivity_experiments(workers, min_size, max_size, step_size);
        }
        if (cmd == "run_structural_vacancy_sensitivity") {
            run_structural_vacancy_sensitivity_experiments(workers, min_size, max_size, step_size);
        }
        if (cmd == "run_structural_longhorizon") {
            run_structural_longhorizon_experiments(workers, min_size, max_size, step_size);
        }
        if (cmd == "run_structural_empty_neighbor_sensitivity") {
            run_structural_empty_neighbor_sensitivity_experiments(workers, min_size, max_size, step_size);
        }
        return 0;
    }
    if (cmd == "summarize") {
        summarize();
        return 0;
    }
    std::cerr << "usage: sgnn_runner [run|run_structural|run_structural_core|run_structural_robustness|run_structural_core_revised|"
                 "run_structural_core_revised_strict|run_structural_affordability_sensitivity|run_structural_vacancy_sensitivity|"
                 "run_structural_longhorizon|run_structural_empty_neighbor_sensitivity "
                 "--workers N --min-size A --max-size B --step-size C [--seeds 11,42] [--include-random-robustness 1] "
                 "[--affordability-margin X --vacancy-fraction X] [--no-frames] "
                 "[--log-decisions --decision-log-dir DIR --candidate-sample-size N] "
                 "[--log-pre-decision-snapshots --snapshot-log-dir DIR --snapshot-max-steps N "
                 "--snapshot-max-decisions N --snapshot-format csv --snapshot-stop-after-limit] | summarize]\n";
    return 1;
}
