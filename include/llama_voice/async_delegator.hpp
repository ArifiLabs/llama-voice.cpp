#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace llama_voice {

enum class DelegatedTaskStatus {
    Running   = 0,
    Completed = 1,
    Failed    = 2,
    Cancelled = 3,
};

inline const char * delegated_task_status_name(DelegatedTaskStatus s) noexcept {
    switch (s) {
        case DelegatedTaskStatus::Running:   return "running";
        case DelegatedTaskStatus::Completed: return "completed";
        case DelegatedTaskStatus::Failed:    return "failed";
        case DelegatedTaskStatus::Cancelled: return "cancelled";
    }
    return "running";
}

struct DelegatedTask {
    std::string         id;
    std::string         label;
    std::string         voice;
    std::string         session_id;
    DelegatedTaskStatus status                   = DelegatedTaskStatus::Running;
    int                 progress_pct             = 0;
    std::string         latest_message;
    std::string         result_text;
    int64_t             created_ms               = 0;
    int64_t             updated_ms               = 0;
    int64_t             last_spoken_progress_ms  = 0;
    int                 progress_min_interval_ms = 8000;
    bool                ack_spoken               = false;
    bool                final_spoken             = false;
};

struct SpokenTaskUpdate {
    std::string task_id;
    std::string label;
    std::string kind;    // "ack" | "progress" | "complete" | "fail"
    std::string text;
    std::string voice;
    std::string urgency; // "normal" | "high"
    std::string session_id;
    int         progress_pct = 0;
};

// Zero-VRAM conversational async task delegator (AmphionLive-style UX for any local/cloud LLM):
// Allows background tools/agents to run while the voice conversation keeps going, spacing out
// progress notes and delivering final results only during quiet pauses without talking over you.
class AsyncTaskDelegator {
public:
    static constexpr size_t kMaxTasks         = 64;
    static constexpr size_t kMaxPendingSpeech = 32;

    std::string create_task(
        const std::string & label,
        const std::string & ack_text,
        const std::string & voice,
        const std::string & session_id,
        int                 progress_min_interval_ms,
        int64_t             now_ms,
        bool *              out_ack_queued = nullptr,
        const std::string & explicit_id    = "") {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string id = explicit_id.empty()
            ? ("task_" + std::to_string(++seq_))
            : explicit_id;

        // Replace existing task if caller explicitly reuses an id
        tasks_.erase(
            std::remove_if(tasks_.begin(), tasks_.end(),
                           [&](const DelegatedTask & t) { return t.id == id; }),
            tasks_.end());
        prune_finished_locked();

        DelegatedTask task;
        task.id                       = id;
        task.label                    = label.empty() ? "Background task" : label;
        task.voice                    = voice;
        task.session_id               = session_id;
        task.status                   = DelegatedTaskStatus::Running;
        task.progress_pct             = 0;
        task.latest_message           = ack_text;
        task.created_ms               = now_ms;
        task.updated_ms               = now_ms;
        task.last_spoken_progress_ms  = now_ms; // space first progress note after initial ack
        task.progress_min_interval_ms = std::clamp(progress_min_interval_ms > 0 ? progress_min_interval_ms : 8000, 1000, 60000);
        tasks_.push_back(task);

        bool ack_queued = false;
        if (!ack_text.empty()) {
            enqueue_speech_locked(SpokenTaskUpdate{
                id, task.label, "ack", ack_text, voice, "normal", session_id, 0
            });
            ack_queued = true;
        }
        if (out_ack_queued) *out_ack_queued = ack_queued;
        return id;
    }

    bool post_progress(
        const std::string & task_id,
        const std::string & text,
        int                 pct,
        bool                force_speak,
        int64_t             now_ms,
        bool *              out_spoken_queued = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        auto * t = find_locked(task_id);
        if (!t || t->status != DelegatedTaskStatus::Running) {
            if (out_spoken_queued) *out_spoken_queued = false;
            return false;
        }
        if (pct >= 0) t->progress_pct = std::clamp(pct, 0, 100);
        if (!text.empty()) t->latest_message = text;
        t->updated_ms = now_ms;

        bool queued = false;
        if (!text.empty()) {
            const bool spacing_ok = force_speak ||
                (t->last_spoken_progress_ms <= 0) ||
                ((now_ms - t->last_spoken_progress_ms) >= static_cast<int64_t>(t->progress_min_interval_ms));
            if (spacing_ok) {
                // Coalesce with any existing unspoken progress note for the same task
                // so stale progress notes never stack up while the user is talking.
                bool replaced = false;
                for (auto & q : pending_speech_) {
                    if (q.task_id == task_id && q.kind == "progress") {
                        q.text         = text;
                        q.progress_pct = t->progress_pct;
                        replaced       = true;
                        break;
                    }
                }
                if (!replaced) {
                    enqueue_speech_locked(SpokenTaskUpdate{
                        t->id, t->label, "progress", text, t->voice, "normal", t->session_id, t->progress_pct
                    });
                }
                queued = true;
            }
        }
        if (out_spoken_queued) *out_spoken_queued = queued;
        return true;
    }

    bool complete_task(
        const std::string & task_id,
        const std::string & result_text,
        const std::string & urgency,
        int64_t             now_ms,
        bool                is_failure = false) {
        std::lock_guard<std::mutex> lk(mu_);
        auto * t = find_locked(task_id);
        if (!t) return false;
        t->status         = is_failure ? DelegatedTaskStatus::Failed : DelegatedTaskStatus::Completed;
        t->progress_pct   = is_failure ? t->progress_pct : 100;
        t->result_text    = result_text;
        t->latest_message = result_text;
        t->updated_ms     = now_ms;

        // Drop any stale unspoken progress notes for this task now that final result is ready
        pending_speech_.erase(
            std::remove_if(pending_speech_.begin(), pending_speech_.end(),
                           [&](const SpokenTaskUpdate & q) {
                               return q.task_id == task_id && (q.kind == "progress" || q.kind == "ack");
                           }),
            pending_speech_.end());

        if (!result_text.empty()) {
            const std::string eff_urg = (urgency == "high") ? "high" : "normal";
            enqueue_speech_locked(SpokenTaskUpdate{
                t->id, t->label, is_failure ? "fail" : "complete", result_text,
                t->voice, eff_urg, t->session_id, t->progress_pct
            });
        }
        return true;
    }

    bool cancel_task(const std::string & task_id, int64_t now_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        auto * t = find_locked(task_id);
        if (!t) return false;
        t->status     = DelegatedTaskStatus::Cancelled;
        t->updated_ms = now_ms;
        pending_speech_.erase(
            std::remove_if(pending_speech_.begin(), pending_speech_.end(),
                           [&](const SpokenTaskUpdate & q) { return q.task_id == task_id; }),
            pending_speech_.end());
        return true;
    }

    // Strict anti-talk-over delivery:
    // Never speaks while the assistant is already speaking; waits until room_is_quiet is true
    // (except urgency=="high" which still waits for the assistant to finish speaking).
    bool pop_ready_speech(
        SpokenTaskUpdate &  out,
        int64_t             now_ms,
        bool                room_is_quiet,
        bool                assistant_speaking,
        const std::string & session_id = "") {
        if (assistant_speaking) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = pending_speech_.begin(); it != pending_speech_.end(); ++it) {
            if (!it->session_id.empty() && !session_id.empty() && it->session_id != session_id) {
                continue;
            }
            if (!room_is_quiet && it->urgency != "high") {
                continue;
            }
            out = std::move(*it);
            pending_speech_.erase(it);
            if (auto * t = find_locked(out.task_id)) {
                if (out.kind == "ack") {
                    t->ack_spoken              = true;
                    t->last_spoken_progress_ms = now_ms;
                } else if (out.kind == "progress") {
                    t->last_spoken_progress_ms = now_ms;
                } else if (out.kind == "complete" || out.kind == "fail") {
                    t->final_spoken = true;
                }
            }
            return true;
        }
        return false;
    }

    bool get_task(const std::string & task_id, DelegatedTask & out) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto & t : tasks_) {
            if (t.id == task_id) {
                out = t;
                return true;
            }
        }
        return false;
    }

    std::vector<DelegatedTask> snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tasks_;
    }

    size_t active_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto & t : tasks_) {
            if (t.status == DelegatedTaskStatus::Running) ++n;
        }
        return n;
    }

    size_t pending_speech_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_speech_.size();
    }

private:
    DelegatedTask * find_locked(const std::string & id) {
        for (auto & t : tasks_) {
            if (t.id == id) return &t;
        }
        return nullptr;
    }

    void prune_finished_locked() {
        while (tasks_.size() >= kMaxTasks) {
            auto it = std::find_if(tasks_.begin(), tasks_.end(),
                                   [](const DelegatedTask & t) { return t.status != DelegatedTaskStatus::Running; });
            if (it != tasks_.end()) tasks_.erase(it);
            else tasks_.erase(tasks_.begin());
        }
    }

    void enqueue_speech_locked(SpokenTaskUpdate upd) {
        if (pending_speech_.size() >= kMaxPendingSpeech) {
            pending_speech_.pop_front();
        }
        pending_speech_.push_back(std::move(upd));
    }

    mutable std::mutex           mu_;
    uint64_t                     seq_ = 0;
    std::vector<DelegatedTask>   tasks_;
    std::deque<SpokenTaskUpdate> pending_speech_;
};

} // namespace llama_voice
