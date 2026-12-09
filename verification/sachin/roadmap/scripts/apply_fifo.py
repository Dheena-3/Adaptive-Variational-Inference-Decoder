import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "software/src/inference/avid_daemon.cpp"; t = p.read_text()
def sub(old, new, count=1):
    global t; n = t.count(old); assert n == count, (old[:60], n); t = t.replace(old, new)
sub('#include "../control/causal_scheduler.h"\n', '#include "../control/causal_scheduler.h"\n#include <deque> /* ADDED (Sachin): --scheduler-fifo */\n')
sub("static int16_t                    g_pending_q78_x[9] = {0};\n", """static int16_t                    g_pending_q78_x[9] = {0};

/* ADDED (Sachin, analysis only): --scheduler-fifo. The stock scheduler keeps one pending slot and every new
 * schedule pushes its due round forward, so with commit delay > window no adaptive commit ever lands. In FIFO
 * mode each scheduled bank lands at its own window_end + delay (newest due bank wins). Default off. */
static bool g_sched_fifo = false;
struct SachinPendingCommit { uint64_t due; int16_t z[9]; int16_t x[9]; };
static std::deque<SachinPendingCommit> g_sched_queue;
static void sachin_sched_schedule(avid_causal_scheduler_t *s, uint64_t window_end, const int16_t z[9]) {
    if (!g_sched_fifo) { avid_scheduler_schedule_commit(s, window_end, z); return; }
    SachinPendingCommit c;
    c.due = window_end + s->commit_delay_rounds;
    std::memcpy(c.z, z, sizeof(c.z));
    std::memcpy(c.x, g_pending_q78_x, sizeof(c.x));
    g_sched_queue.push_back(c);
}
static bool sachin_sched_poll(avid_causal_scheduler_t *s, uint64_t now, int16_t out[9]) {
    if (!g_sched_fifo) return avid_scheduler_poll_commit_ready(s, now, out);
    if (g_sched_queue.empty() || now < g_sched_queue.front().due) return false;
    SachinPendingCommit c = g_sched_queue.front(); g_sched_queue.pop_front();
    while (!g_sched_queue.empty() && now >= g_sched_queue.front().due) { c = g_sched_queue.front(); g_sched_queue.pop_front(); }
    std::memcpy(out, c.z, sizeof(c.z));
    std::memcpy(g_pending_q78_x, c.x, sizeof(c.x));
    s->active_epoch_id++;
    return true;
}
""")
sub("avid_scheduler_poll_commit_ready(&g_scheduler, ", "sachin_sched_poll(&g_scheduler, ", 2)
sub("avid_scheduler_schedule_commit(&g_scheduler, ", "sachin_sched_schedule(&g_scheduler, ", 1)
sub('        } else if (std::strcmp(argv[i], "--calibration-labels") == 0) {\n',
    '        } else if (std::strcmp(argv[i], "--scheduler-fifo") == 0) {\n            g_sched_fifo = true; /* ADDED (Sachin) */\n        } else if (std::strcmp(argv[i], "--calibration-labels") == 0) {\n')
p.write_text(t); print("fifo patch applied")
