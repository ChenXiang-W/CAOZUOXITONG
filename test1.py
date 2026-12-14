import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import gridspec

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class PageTableItem:
    def __init__(self):
        self.frame = -1
        self.valid = False
        self.referenced = False
        self.modified = False
        self.load_time = 0
        self.access_cnt = 0


class TLBEntry:
    def __init__(self, page=0, frame=-1):
        self.page = page
        self.frame = frame


class VirtualMemorySim:
    def __init__(self, page_size: int, phys_frame_cnt: int, tlb_size: int, tlb_hit_rate_sim=None):
        self.page_size = page_size
        self.phys_frame_cnt = phys_frame_cnt
        self.page_table = dict()
        self.physical_memory = [-1] * phys_frame_cnt
        self.tlb_size = tlb_size
        self.tlb: list[TLBEntry] = []
        self.tlb_hit_rate_sim = tlb_hit_rate_sim
        self.tick = 0
        self.page_fault_cnt = 0
        self.tlb_hit = 0
        self.tlb_miss = 0
        self.ref_str = []
        self.log = []

    def reset(self):
        self.page_table.clear()
        for i in range(self.phys_frame_cnt):
            self.physical_memory[i] = -1
        self.tlb.clear()
        self.tick = 0
        self.page_fault_cnt = 0
        self.tlb_hit = 0
        self.tlb_miss = 0
        self.log.clear()
        if hasattr(self, "_clock_ptr"):
            delattr(self, "_clock_ptr")
        if hasattr(self, "_nclock_ptr"):
            delattr(self, "_nclock_ptr")

    def _get_or_create_pte(self, page_no):
        if page_no not in self.page_table:
            self.page_table[page_no] = PageTableItem()
        return self.page_table[page_no]

    def tlb_lookup(self, page_no):
        if self.tlb_size <= 0:
            self.tlb_miss += 1
            return -1
        if self.tlb_hit_rate_sim is not None:
            r = random.random()
            if r < self.tlb_hit_rate_sim:
                self.tlb_hit += 1
                pte = self._get_or_create_pte(page_no)
                return pte.frame if pte.valid else -1
            else:
                self.tlb_miss += 1
                return -1
        for idx, entry in enumerate(self.tlb):
            if entry.page == page_no:
                self.tlb_hit += 1
                e = self.tlb.pop(idx)
                self.tlb.insert(0, e)
                return e.frame
        self.tlb_miss += 1
        return -1

    def tlb_update(self, page_no, frame_no):
        if self.tlb_hit_rate_sim is not None:
            return
        if self.tlb_size <= 0:
            return
        for i, e in enumerate(self.tlb):
            if e.page == page_no:
                self.tlb.pop(i)
                break
        if len(self.tlb) >= self.tlb_size:
            self.tlb.pop()
        self.tlb.insert(0, TLBEntry(page_no, frame_no))

    def find_free_frame(self):
        for idx, val in enumerate(self.physical_memory):
            if val == -1:
                return idx
        return -1

    def select_victim(self, algo: str, ref_str, curr_idx):
        resident_pages = [p for p in self.physical_memory if p != -1]
        if algo == "OPT":
            max_dist = -1
            victim = resident_pages[0]
            for p in resident_pages:
                next_pos = len(ref_str)
                for i in range(curr_idx + 1, len(ref_str)):
                    if ref_str[i] == p:
                        next_pos = i
                        break
                dist = next_pos - curr_idx
                if dist > max_dist:
                    max_dist = dist
                    victim = p
            return victim
        elif algo == "FIFO":
            victim = resident_pages[0]
            min_load = self.page_table[victim].load_time
            for p in resident_pages:
                t = self.page_table[p].load_time
                if t < min_load:
                    min_load = t
                    victim = p
            return victim
        elif algo == "LRU":
            victim = resident_pages[0]
            min_load = self.page_table[victim].load_time
            for p in resident_pages:
                t = self.page_table[p].load_time
                if t < min_load:
                    min_load = t
                    victim = p
            return victim
        elif algo == "LFU":
            victim = resident_pages[0]
            min_cnt = self.page_table[victim].access_cnt
            for p in resident_pages:
                c = self.page_table[p].access_cnt
                if c < min_cnt:
                    min_cnt = c
                    victim = p
            return victim
        elif algo == "CLOCK":
            if not hasattr(self, '_clock_ptr'):
                self._clock_ptr = 0
            while True:
                frame_no = self._clock_ptr % self.phys_frame_cnt
                page_in_frame = self.physical_memory[frame_no]
                if page_in_frame == -1:
                    self._clock_ptr += 1
                    continue
                pte = self.page_table[page_in_frame]
                if pte.referenced is False:
                    self._clock_ptr += 1
                    return page_in_frame
                else:
                    pte.referenced = False
                    self._clock_ptr += 1
        elif algo == "NCLOCK":
            if not hasattr(self, '_nclock_ptr'):
                self._nclock_ptr = 0
            resident_set = set(resident_pages)
            for cls in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                start = self._nclock_ptr
                while True:
                    frame_no = self._nclock_ptr % self.phys_frame_cnt
                    page_in_frame = self.physical_memory[frame_no]
                    self._nclock_ptr += 1
                    if page_in_frame in resident_set:
                        pte = self.page_table[page_in_frame]
                        r, m = int(pte.referenced), int(pte.modified)
                        if (r, m) == cls:
                            return page_in_frame
                    if self._nclock_ptr % self.phys_frame_cnt == start % self.phys_frame_cnt:
                        break
            return resident_pages[0]
        else:
            raise Exception("不支持算法")

    def access_memory(self, logic_addr, algo: str, ref_str, curr_idx):
        page_no = logic_addr // self.page_size
        offset = logic_addr % self.page_size
        self.tick += 1
        pte = self._get_or_create_pte(page_no)
        tlb_frame = self.tlb_lookup(page_no)
        page_fault = False
        victim_page = None
        if tlb_frame != -1:
            pte.referenced = True
            pte.access_cnt += 1
        else:
            if pte.valid:
                pte.referenced = True
                pte.access_cnt += 1
                self.tlb_update(page_no, pte.frame)
            else:
                page_fault = True
                self.page_fault_cnt += 1
                free_frame = self.find_free_frame()
                if free_frame != -1:
                    frame_assign = free_frame
                else:
                    victim_page = self.select_victim(algo, ref_str, curr_idx)
                    victim_pte = self.page_table[victim_page]
                    frame_assign = victim_pte.frame
                    victim_pte.valid = False
                    self.physical_memory[frame_assign] = -1
                self.physical_memory[frame_assign] = page_no
                pte.frame = frame_assign
                pte.valid = True
                pte.load_time = self.tick
                pte.referenced = True
                pte.access_cnt += 1
                self.tlb_update(page_no, frame_assign)
        log_line = {
            "tick": self.tick,
            "page": page_no,
            "page_fault": page_fault,
            "victim": victim_page,
            "phys_mem": self.physical_memory.copy()
        }
        self.log.append(log_line)
        return page_fault

    def run_simulation(self, ref_sequence, algo):
        self.reset()
        self.ref_str = ref_sequence
        for idx, page in enumerate(ref_sequence):
            logic_addr = page * self.page_size
            self.access_memory(logic_addr, algo, ref_sequence, idx)
        total = len(ref_sequence)
        fault_rate = self.page_fault_cnt / total if total > 0 else 0
        tlb_hit_ratio = self.tlb_hit / (self.tlb_hit + self.tlb_miss) if (self.tlb_hit + self.tlb_miss) > 0 else 0
        tlb_time = 10
        mem_time = 100
        page_fault_overhead = 3000
        eat = tlb_hit_ratio * (tlb_time + mem_time) + (1 - tlb_hit_ratio) * (
                tlb_time + mem_time + self.page_fault_cnt / total * page_fault_overhead)
        return {
            "algo": algo,
            "total_access": total,
            "page_fault": self.page_fault_cnt,
            "page_fault_rate": fault_rate,
            "tlb_hit_ratio": tlb_hit_ratio,
            "EAT": eat,
            "log": self.log
        }


def print_static_report(ret):
    print("-" * 70)
    print(f"算法：{ret['algo']:6s} | 总访问:{ret['total_access']:3d} | 缺页:{ret['page_fault']:3d} | 缺页率:{ret['page_fault_rate']:.4f} | TLB命中率:{ret['tlb_hit_ratio']:.4f} | EAT={ret['EAT']:.2f} ns")
    print("-" * 70)


def main():
    PAGE_SIZE = 1024
    all_algos = ["OPT", "FIFO", "LRU", "LFU", "CLOCK", "NCLOCK"]
    print("==== 请求分页页面置换模拟器【纯Matplotlib键盘交互版】 ====")
    print("支持算法：", "/".join(all_algos))
    algo = input("请输入置换算法：").strip()
    if algo not in all_algos:
        print("输入错误，默认使用 LRU")
        algo = "LRU"

    phys_frame_cnt = int(input("输入物理块数量(2‑16):").strip())
    tlb_size = int(input("输入TLB大小(0‑32):").strip())
    ref_input = input("输入页引用串，空格分割：").strip()
    if not ref_input:
        ref_seq = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]
        print(f"使用默认引用串 {ref_seq}")
    else:
        ref_seq = list(map(int, ref_input.split()))

    sim = VirtualMemorySim(PAGE_SIZE, phys_frame_cnt, tlb_size)
    sim_res = sim.run_simulation(ref_seq, algo)
    print_static_report(sim_res)

    log_data = sim_res["log"]
    total_frames = len(log_data)

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("请求分页置换模拟 | 按键：n=单步 空格=播放/暂停 r=重置", fontsize=14)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1.3])
    ax_belady = fig.add_subplot(gs[0, 0])
    ax_heatmap = fig.add_subplot(gs[0, 1])
    ax_anim = fig.add_subplot(gs[1, :])

    # -------- Belady 曲线 --------
    frame_list = list(range(2, 11))
    curve_algos = ["OPT", "FIFO", "LRU", "CLOCK"]
    data = {a: [] for a in curve_algos}
    for frm in frame_list:
        s_tmp = VirtualMemorySim(PAGE_SIZE, frm, 0)
        for a in curve_algos:
            r = s_tmp.run_simulation(ref_seq, a)
            data[a].append(r["page_fault_rate"])
    markers = ['o', 's', '^', 'D']
    for idx, a in enumerate(curve_algos):
        ax_belady.plot(frame_list, data[a], marker=markers[idx], label=a, linewidth=2)
    ax_belady.set_title("缺页率‑物理块数（Belady异常）")
    ax_belady.set_xlabel("物理块数目")
    ax_belady.set_ylabel("缺页率")
    ax_belady.legend()
    ax_belady.grid(alpha=0.3)

    # -------- 热力图 --------
    seq_fault = [1 if x["page_fault"] else 0 for x in log_data]
    cols = 10
    rows = (len(seq_fault)+cols-1)//cols
    mat = np.zeros((rows, cols))
    for i, v in enumerate(seq_fault):
        mat[i//cols][i%cols] = v
    im = ax_heatmap.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax_heatmap, shrink=0.6, label="0=命中 1=缺页")
    ax_heatmap.set_title(f"访问序列热力图 {algo}")
    ax_heatmap.set_xticks(range(cols))
    ax_heatmap.set_yticks(range(rows))

    # -------- 动画轴初始化 --------
    n_frame = len(log_data[0]["phys_mem"])
    max_p = max((p for it in log_data for p in it["phys_mem"] if p != -1), default=5)
    bars = ax_anim.bar(range(n_frame), [0]*n_frame)
    ax_anim.set_ylim(-2, max_p+2)
    ax_anim.set_xlabel("物理帧编号")
    ax_anim.set_ylabel("驻留页号")

    state = {
        "idx": 0,
        "play": False
    }

    def update_canvas():
        idx = state["idx"]
        if idx >= total_frames:
            state["play"] = False
            return
        item = log_data[idx]
        for i, bar in enumerate(bars):
            val = item["phys_mem"][i]
            bar.set_height(val if val != -1 else 0)
            bar.set_color("#ff4444" if item["page_fault"] else "#22bb22")
        ax_anim.set_title(f"第{item['tick']}次访问，页:{item['page']} {'【缺页】' if item['page_fault'] else '【命中】'}")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == 'n':
            if state["idx"] < total_frames:
                state["idx"] += 1
                update_canvas()
        elif event.key == ' ':
            state["play"] = not state["play"]
        elif event.key == 'r':
            state["idx"] = 0
            state["play"] = False
            update_canvas()

    timer = fig.canvas.new_timer(interval=600)
    def timer_callback():
        if state["play"] and state["idx"] < total_frames:
            state["idx"] +=1
            update_canvas()
    timer.add_callback(timer_callback)
    timer.start()

    fig.canvas.mpl_connect('key_press_event', on_key)
    update_canvas()
    plt.tight_layout(rect=[0,0,1,0.96])
    print("\n===== 窗口键盘操作 =====")
    print(" n      : 单步执行一次访问（答辩推荐）")
    print(" 空格   : 自动播放 / 暂停")
    print(" r      : 重置动画回到开头")
    print("关闭图形窗口程序结束")
    plt.show()
    timer.stop()

if __name__ == "__main__":
    main()
