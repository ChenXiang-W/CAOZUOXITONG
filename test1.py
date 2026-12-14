import random
import os
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

"""测试"""
class PageTableItem:
    """页表项"""
    def __init__(self):
        self.frame = -1         # 物理帧号，-1代表不在内存
        self.valid = False      # 有效位（是否驻留内存）
        self.referenced = False # 访问位
        self.modified = False   # 修改位
        self.load_time = 0      # 装入内存时刻(FIFO)
        self.access_cnt = 0     # 访问计数(LFU)

class TLBEntry:
    """TLB快表项"""
    def __init__(self, page=0, frame=-1):
        self.page = page
        self.frame = frame

class VirtualMemorySim:
    def __init__(self, page_size: int, phys_frame_cnt: int, tlb_size: int, tlb_hit_rate_sim=None):
        self.page_size = page_size
        self.phys_frame_cnt = phys_frame_cnt  # 物理块数目
        self.page_table = dict()              # key:页号，value:PageTableItem
        self.physical_memory = [-1]*phys_frame_cnt # 物理帧，存页号；-1空闲

        # TLB配置
        self.tlb_size = tlb_size
        self.tlb: list[TLBEntry] = []
        self.tlb_hit_rate_sim = tlb_hit_rate_sim # 若不为None，直接模拟命中率（可选）

        self.tick = 0
        self.page_fault_cnt = 0
        self.hit_cnt = 0
        self.tlb_hit = 0
        self.tlb_miss = 0

        # 统计
        self.ref_str = []
        self.log = []

    def reset(self):
        """重置模拟器状态，跑新的引用串前调用"""
        self.page_table.clear()
        for i in range(self.phys_frame_cnt):
            self.physical_memory[i] = -1
        self.tlb.clear()
        self.tick = 0
        self.page_fault_cnt = 0
        self.hit_cnt = 0
        self.tlb_hit = 0
        self.tlb_miss = 0
        self.log.clear()
        if hasattr(self,"_clock_ptr"): delattr(self,"_clock_ptr")
        if hasattr(self,"_nclock_ptr"): delattr(self,"_nclock_ptr")

    def _get_or_create_pte(self, page_no):
        if page_no not in self.page_table:
            self.page_table[page_no] = PageTableItem()
        return self.page_table[page_no]

    def tlb_lookup(self, page_no):
        """TLB查询，返回帧号；找不到返回-1"""
        if self.tlb_hit_rate_sim is not None:
            # 模式：直接模拟命中率，不维护真实TLB内容
            r = random.random()
            if r < self.tlb_hit_rate_sim:
                self.tlb_hit +=1
                pte = self._get_or_create_pte(page_no)
                return pte.frame if pte.valid else -1
            else:
                self.tlb_miss +=1
                return -1
        # 真实TLB模拟
        for idx, entry in enumerate(self.tlb):
            if entry.page == page_no:
                self.tlb_hit += 1
                # 简单LRU：移到队头
                e = self.tlb.pop(idx)
                self.tlb.insert(0, e)
                return e.frame
        self.tlb_miss += 1
        return -1

    def tlb_update(self, page_no, frame_no):
        """缺页处理完后更新TLB"""
        if self.tlb_hit_rate_sim is not None:
            return
        # 已存在则移除
        for i, e in enumerate(self.tlb):
            if e.page == page_no:
                self.tlb.pop(i)
                break
        if len(self.tlb) >= self.tlb_size:
            self.tlb.pop()
        self.tlb.insert(0, TLBEntry(page_no, frame_no))

    def find_free_frame(self):
        """找空闲物理帧，返回帧号；无空闲返回-1"""
        for idx, val in enumerate(self.physical_memory):
            if val == -1:
                return idx
        return -1

    def select_victim(self, algo: str, ref_str, curr_idx):
        """置换算法选择牺牲页
        algo: OPT/FIFO/LRU/LFU/CLOCK/NCLOCK(改进Clock NRU)
        curr_idx：当前访问在引用串的下标，OPT需要看未来引用
        """
        resident_pages = [p for p in self.physical_memory if p != -1]

        if algo == "OPT":
            max_dist = -1
            victim = resident_pages[0]
            for p in resident_pages:
                # 找该页下一次出现位置，没有则无穷远
                next_pos = len(ref_str)
                for i in range(curr_idx+1, len(ref_str)):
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
            # 简单Clock循环指针
            if not hasattr(self, '_clock_ptr'):
                self._clock_ptr = 0
            while True:
                frame_no = self._clock_ptr % self.phys_frame_cnt
                page_in_frame = self.physical_memory[frame_no]
                if page_in_frame == -1:
                    self._clock_ptr +=1
                    continue
                pte = self.page_table[page_in_frame]
                if pte.referenced is False:
                    self._clock_ptr += 1
                    return page_in_frame
                else:
                    pte.referenced = False
                    self._clock_ptr +=1

        elif algo == "NCLOCK":
            # 改进Clock NRU，四类 (R,M):00→01→10→11
            if not hasattr(self, '_nclock_ptr'):
                self._nclock_ptr = 0
            resident_set = set(resident_pages)
            for cls in [(0,0), (0,1), (1,0), (1,1)]:
                start = self._nclock_ptr
                while True:
                    frame_no = self._nclock_ptr % self.phys_frame_cnt
                    page_in_frame = self.physical_memory[frame_no]
                    self._nclock_ptr += 1
                    if page_in_frame in resident_set:
                        pte = self.page_table[page_in_frame]
                        r, m = int(pte.referenced), int(pte.modified)
                        if (r,m) == cls:
                            return page_in_frame
                    if self._nclock_ptr % self.phys_frame_cnt == start % self.phys_frame_cnt:
                        break
            # 兜底
            return resident_pages[0]
        else:
            raise Exception("不支持算法")

    def access_memory(self, logic_addr, algo:str, ref_str, curr_idx):
        """访问逻辑地址，返回是否缺页，处理缺页中断"""
        page_no = logic_addr // self.page_size
        offset = logic_addr % self.page_size
        self.tick += 1
        pte = self._get_or_create_pte(page_no)

        # TLB查找
        tlb_frame = self.tlb_lookup(page_no)
        hit_memory = False
        page_fault = False
        victim_page = None

        if tlb_frame != -1:
            # TLB命中
            hit_memory = True
            pte.referenced = True
            pte.access_cnt += 1
        else:
            if pte.valid:
                # TLB未命中，但页表命中
                hit_memory = True
                pte.referenced = True
                pte.access_cnt += 1
                self.tlb_update(page_no, pte.frame)
            else:
                # ====== 缺页中断 ======
                page_fault = True
                self.page_fault_cnt += 1
                free_frame = self.find_free_frame()
                if free_frame != -1:
                    # 直接装入空闲帧
                    frame_assign = free_frame
                else:
                    # 需要置换
                    victim_page = self.select_victim(algo, ref_str, curr_idx)
                    victim_pte = self.page_table[victim_page]
                    frame_assign = victim_pte.frame
                    # 淘汰旧页
                    victim_pte.valid = False
                    self.physical_memory[frame_assign] = -1

                # 将当前页装入frame_assign
                self.physical_memory[frame_assign] = page_no
                pte.frame = frame_assign
                pte.valid = True
                pte.load_time = self.tick
                pte.referenced = True
                pte.access_cnt += 1
                self.tlb_update(page_no, frame_assign)

        log_line = {
            "tick": self.tick,
            "logic_addr": logic_addr,
            "page": page_no,
            "offset": offset,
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
        fault_rate = self.page_fault_cnt / total if total>0 else 0
        # EAT 有效访问时间
        tlb_hit_ratio = self.tlb_hit/(self.tlb_hit+self.tlb_miss) if (self.tlb_hit+self.tlb_miss)>0 else 0
        tlb_time = 10
        mem_time = 100
        page_fault_overhead = 3000
        eat = tlb_hit_ratio*(tlb_time+mem_time) + (1-tlb_hit_ratio)*(tlb_time + mem_time + self.page_fault_cnt/total * page_fault_overhead)
        return {
            "algo": algo,
            "total_access": total,
            "page_fault": self.page_fault_cnt,
            "page_fault_rate": fault_rate,
            "tlb_hit_ratio": tlb_hit_ratio,
            "EAT": eat,
            "log": self.log
        }


def load_ref_from_file(filepath):
    """从文件读取引用串，每行一个数字"""
    arr = []
    with open(filepath,"r",encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.isdigit():
                arr.append(int(s))
    return arr

def generate_random_ref(total_cnt, max_page=15, local_ratio=0.7):
    """生成带局部性的引用串（真实程序特征，不要完全随机）"""
    res = []
    hot_pages = list(range(0, max_page//2))
    for _ in range(total_cnt):
        if random.random() < local_ratio:
            p = random.choice(hot_pages)
        else:
            p = random.randint(0, max_page)
        res.append(p)
    return res

def draw_bar_chart(results):
    """柱状图：各个算法缺页率对比"""
    alg_names = [r["algo"] for r in results]
    fault_rates = [r["page_fault_rate"] for r in results]
    plt.figure(figsize=(9,5))
    bars = plt.bar(alg_names, fault_rates, color=["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b"])
    for bar,val in zip(bars, fault_rates):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f"{val:.3f}", ha="center")
    plt.title("各置换算法缺页率对比")
    plt.ylabel("缺页率")
    plt.grid(axis='y',alpha=0.3)
    plt.tight_layout()
    plt.savefig("./algo_compare_bar.png",dpi=150)
    print("已保存图片 algo_compare_bar.png")

def draw_belady_curve(ref_str):
    """绘制Belady异常曲线，物理块2~10"""
    frame_list = list(range(2,11))
    algos_curve = ["OPT","FIFO","LRU","CLOCK"]
    data = {}
    for alg in algos_curve:
        data[alg] = []
    for frm in frame_list:
        sim = VirtualMemorySim(page_size=1024, phys_frame_cnt=frm, tlb_size=0)
        for alg in algos_curve:
            ret = sim.run_simulation(ref_str, alg)
            data[alg].append(ret["page_fault_rate"])
    plt.figure(figsize=(10,6))
    for alg in algos_curve:
        plt.plot(frame_list, data[alg], marker='o', label=alg)
    plt.title("缺页率随物理块数量变化（观察Belady异常：FIFO）")
    plt.xlabel("物理块数目")
    plt.ylabel("缺页率")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("./belady_curve.png",dpi=150)
    print("已保存图片 belady_curve.png")


def print_report(ret):
    print("="*80)
    print(f"算法：{ret['algo']}")
    print(f"总访问次数：{ret['total_access']}  缺页次数：{ret['page_fault']}  缺页率：{ret['page_fault_rate']:.4f}")
    print(f"TLB命中率：{ret['tlb_hit_ratio']:.4f}   有效访问时间EAT={ret['EAT']:.2f} ns")
    print("访问过程明细：")
    for item in ret['log']:
        fault_mark = "✘缺页" if item['page_fault'] else "✔命中"
        victim = f" 淘汰页={item['victim']}" if item['victim'] is not None else ""
        print(f"t{item['tick']:2d} | 访问页:{item['page']:2d} {fault_mark} {victim} | 内存帧状态:{item['phys_mem']}")
    print("="*80+"\n")


def main():
    PAGE_SIZE = 1024
    PHYS_FRAME_COUNT = 4
    TLB_SIZE = 4

    print("==== 请求分页页面置换模拟器 ====")
    print("输入模式：1手动输入引用串；2文件读取；3随机生成带局部性引用串")
    mode = input("请选择模式(1/2/3):").strip()
    ref = []
    if mode == "1":
        s = input("输入页号序列，空格分割：")
        ref = list(map(int, s.split()))
    elif mode == "2":
        fp = input("输入文件路径：").strip()
        ref = load_ref_from_file(fp)
    elif mode == "3":
        cnt = int(input("生成访问次数："))
        ref = generate_random_ref(cnt, max_page=12, local_ratio=0.7)
        print(f"生成引用串：{ref}")
    else:
        print("输入错误，使用测试样例引用串")
        ref = [7,0,1,2,0,3,0,4,2,3,0,3,2,1,2,0,1,7,0,1]

    algos = ["OPT","FIFO","LRU","LFU","CLOCK","NCLOCK"]
    sim = VirtualMemorySim(page_size=PAGE_SIZE, phys_frame_cnt=PHYS_FRAME_COUNT, tlb_size=TLB_SIZE)

    result_list = []
    for alg in algos:
        res = sim.run_simulation(ref, alg)
        result_list.append(res)
        print_report(res)

    # 绘制可视化图表
    draw_bar_chart(result_list)
    draw_belady_curve(ref)
    plt.show()

    # Belady异常控制台输出
    print("\n---------- Belady异常验证（FIFO，物理块从2→10） ----------")
    for frame_num in range(2,11):
        sim2 = VirtualMemorySim(page_size=PAGE_SIZE, phys_frame_cnt=frame_num, tlb_size=0)
        r = sim2.run_simulation(ref, "FIFO")
        print(f"物理块={frame_num}，缺页次数={r['page_fault']}，缺页率={r['page_fault_rate']:.4f}")


if __name__ == "__main__":
    main()
