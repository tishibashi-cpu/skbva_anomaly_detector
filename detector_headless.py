#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
detector_headless.py — 末次さんの検知プログラムを GUI なしで回す雛形（v0.1）

方針: Anomaly_Detection_112p.py を【一行も書き換えず】import し、判定中核だけを呼ぶ。
      tkinter / matplotlib の GUI 呼び出しはスタブ（無害な空処理）で抑える。
      判定関数が結果を *_Class2_Result_*.txt 等に保存するので、そのあと
      state_builder で dashboard_state.json を更新する。

┌─ 重要 ───────────────────────────────────────────────────────┐
│ このファイルは EPICS / kblogrd のある実機 (kekb-co-userNN) でしか動きません。  │
│ 手元では検証できないため、実機で動かしながら詰めてください。特に:               │
│   ・CCG_N（CCG総数）… 実機の 112p で `grep LER_CCG_n` で確認して設定          │
│   ・No_STD_Abort / Cn_Beam の細かい分岐 … Main_Command_LER の該当行を参照     │
│   ・EPICS アボートトリガ … --watch で実装済み。引数なしは間隔ポーリング          │
└──────────────────────────────────────────────────────────────┘

対応関係（112p の Main_Command_LER の判定パイプラインを移植）:
  Define_Date_Range → No_Beam 判定
  Get_Fit_STD_*  （基準データ取得＋回帰）
  Get_Fit_CHK_*  （調査データ取得＋回帰）
  Get_DIF_*      （差分）
  Find_Abnormal_*（判定＋結果ファイル保存） ← ここまでが self 不要
  ※ Record_Freq_plot / Find_Possible_Cause は self(GUI)依存なのでスキップ。
     カウントは state_builder で再現済み。原因は後段で接続。
"""

import os

# ── 0. BLAS/TensorFlow のスレッド数を1に固定 ─────────────────────────────
# 【実機で確認された不具合】--watch 実行時、python3 プロセスの CPU使用率が1000%超
# （10コア分以上）に達することがあった。原因は numpy(OpenBLAS)・TensorFlow のいずれも
# 既定では「使えるだけのコア数」を毎回の計算にフル動員しようとすること
# （このサーバーの OpenBLAS は MAX_THREADS=64）。本プログラムは CCG約600台・
# 温度計1550+1260台・流量計678台…のように**多数のPVを逐次ループしながら小さな配列に
# 対して統計計算する**ため、この既定挙動は逆効果でしかない：計算1回は軽いのに、
# 呼び出しのたびにスレッドプールを総動員しようとしてスレッド生成/同期のオーバーヘッドが
# 積み上がる。さらに --watch は CCG本体・IP・温度計・機器劣化・流量計のjudgeを別スレッドで
# 並行実行する設計（第II部 7 章）なので、各スレッドがそれぞれ全コアを奪い合い**多重に競合**
# する。各ライブラリがスレッド数を読むのは import 時（正確には初期化時）なので、
# この設定は他の import より前に置く必要がある（numpy/TensorFlow は legacy/ の CCG本体
# 経由で間接的に import されるため、うっかり後回しにしやすい）。
# 既に環境変数で明示指定されていればそれを優先する（setdefault）。
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
          "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
import threading
import datetime

# ── 1. GUI を無害化してから 112p を import する ───────────────────────────

# matplotlib を画面に出さない（ヘッドレス）
import matplotlib
matplotlib.use("Agg")

# tkinter.messagebox を no-op に。判定関数がエラー時に呼ぶが、表示は不要。
# 抑制した内容はログに残してあとで追えるようにする。
import tkinter.messagebox as _mb
def _suppress(title="", msg="", *a, **k):
    print("[messagebox抑制] %s: %s" % (title, msg))
    return "ok"
_mb.showinfo = _suppress
_mb.showwarning = _suppress
_mb.showerror = _suppress

# ── ディレクトリ構成 ──────────────────────────────────────────────────
#   HERE/                    ← このスクリプト・state_builder・dashboard・CSV
#   HERE/legacy/             ← 末次プログラム本体 + 実行時データ(モデル/.sh/結果ファイル)
# 末次プログラムは I/O をすべて CWD 相対で行う（'sh LERD01CCG.sh ...'、
# load_model('model_*.h5')、np.save('*_Result_*') など）。そのため判定を回す前に
# CWD を legacy/ へ移す。一方、CSV と dashboard_state.json はトップに置くので、
# それらは __file__ 基準の絶対パスで参照し、chdir の影響を受けないようにする。
HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY_DIR = os.path.join(HERE, "legacy")
# 現在の検知状態（リング別の検知時刻・ビームON/OFF）をトップに残す。
# state_builder がヘッダ（最終チェック・ビーム状態）と異常の実時刻フィルタに使う。
STATUS_FILE = os.path.join(HERE, "detector_status.json")


def _record_status(ring, no_beam, check_time):
    """detector_status.json にこのリングの検知時刻・ビーム有無を記録する。"""
    import json
    try:
        with open(STATUS_FILE, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:
        st = {}
    st[ring] = {"check_time": check_time, "beam_on": (no_beam == 0)}
    try:
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=2)
    except Exception as ex:
        print("[%s] detector_status 書き込み失敗: %s" % (ring, ex))

# 112p を import（`if __name__ == "__main__"` ブロックは実行されない＝Tk()もmainloopも起動しない）
# 末次さんの本体はファイル名・中身とも無改変のまま legacy/ に置く。
DETECTOR_MODULE = "Anomaly_Detection_112p"
sys.path.insert(0, LEGACY_DIR)   # legacy/ から 112p 本体を import
sys.path.insert(0, HERE)         # トップから state_builder / ccg_pv を import
det = __import__(DETECTOR_MODULE)

# state_builder / ccg_pv（トップに置く）
import state_builder
import ccg_pv

# 監視 CCG リストは CSV（最新の監視対象）から読む。CSV はトップに置く。
# chdir で CWD が legacy/ に移っても読めるよう、絶対パスにしておく。
LER_CSV = os.path.join(HERE, "pv_info", "LER_CCG_PV.csv")
HER_CSV = os.path.join(HERE, "pv_info", "HER_CCG_PV.csv")
_LER_PV = ccg_pv.load_side_rooms(LER_CSV)
_HER_PV = ccg_pv.load_side_rooms(HER_CSV)

# 112p が内部（GUI選択リスト・CCG_n 算出）で使う PVリストも CSV ベースに統一する。
# 112p 本体は無改変のまま、import 後に Make_*_Record を CSV 版へ差し替える（モンキーパッチ）。
det.Make_LER_Record = lambda _lst: ccg_pv.load_side_rooms(LER_CSV)
det.Make_HER_Record = lambda _lst: ccg_pv.load_side_rooms(HER_CSV)

# 末次プログラムの CWD 相対 I/O を legacy/ に向ける（モデル・.sh・結果ファイル一式）。
os.chdir(LEGACY_DIR)

# ── 2. 設定（GUI 入力の代わり）─────────────────────────────────────────

CONFIG = {
    "Method":           "FNN",      # 回帰モデル種別（112p では 'FNN' 固定運用）
    "Class_Method":     "Keras",    # 判定器: "Keras"（学習済み.h5）or "SDM"（自前重み）
    "Last_Refd":        5.0,        # 基準データ最終日 = 5 日前（GUI 版の初期値と同じ）
    "Ref_Pd":           3.0,        # 基準期間 = 3 日（＝8〜5日前。温度計のローリング基準と同じ）
    "File_Save_Para":   1,          # 結果を蓄積ファイルに保存（レガシーは `File_Save_Para == 1` で判定。文字列だと保存されない）
    "Plot_Para":        0,          # 0 = プロットしない（ヘッドレス）
    "Run_Mode":         "Auto",     # 自動モード
    "Auto_Mode":        "Abt Trg",  # "Abt Trg"=アボートトリガ / "Cns Intr"=一定間隔
    "Cns_Mode":         0,          # LER_trg_cns 相当（0/1）… 実機で確認
    "Arun":             0,          # LER_auto_run 相当（初回 0）… 実機で確認
    "Hadv":             4.0,        # 一定間隔の時間 [h]
    "Check_Record_Name": "none",    # 自動検知では個別指定なし
}

# 定期チェック/--once で渡す「現在時刻」を何分過去にずらすか。
# レガシーは調査期間の終端を Abort_Timing + minit_advance(≈2分) で決めるため、
# 「今」を渡すと終端が現在時刻に張り付き、側室(D01〜D12)を順番に取得する間に
# 時刻が進んで側室ごとに時刻点数(行数)がずれ、Get_Fit_CHK_Strg の連結(axis=1)で
# 落ちる（特に長時間連続フィル時）。終端を数分過去に固定すれば全側室が完成済みの
# 同一データを取得し行数が揃う。データ鮮度を数分犠牲にするだけで監視には影響しない。
# アボートで走る本来の検知（make_cb が実アボート時刻を渡す経路）には適用しない。
CHK_LAG_MIN = 10

# ── イオンポンプ放電電流の judge を検知サイクルに相乗りさせる設定 ──
# ── イオンポンプ放電電流の judge を検知サイクルに相乗りさせる設定 ──
#   IP_JUDGE_ROLLING=False（既定）: 従来どおり、別途 `python ip_judge.py learn …` で一度作って
#   固定した ip_models.json を使い続ける方式（CCG の .h5 と同じ思想）。実機確認の結果、3日程度の
#   ローリング基準窓では放電フィットに必要な圧力レンジ変動が不足しがちで sev3 を見逃す事例が
#   出たため、当面は固定モデルを既定とする（温度計は中央値ベースで窓長に強いため対象外）。
#   IP_JUDGE_ROLLING=True: CCG/温度計と同じく、judge のたびに直近数日（既定 8〜5日前）から
#   健全モデルを作り直してから比較する。モデルが無ければスキップ（操作者に learn を促すメッセージ）。
IP_JUDGE_ENABLE     = True
IP_JUDGE_ROLLING    = False         # 既定 False（固定モデル方式）。3日程度の基準窓では放電フィット
                                    # に必要な圧力レンジ変動が不足しがちで sev3 の見逃しが出うるため、
                                    # 実機確認の結果、温度計と違い IP は当面ローリング化を見送る。
                                    # True にすれば CCG/温度計と同じローリング基準に切り替えられる。
IP_REF_LAST_DAYS    = 5.0           # ローリング基準: 何日前まで（温度計と同じ既定）
IP_REF_DAYS         = 3.0           # ローリング基準: 期間の長さ（既定 8〜5日前）
IP_JUDGE_EVERY_SEC  = 4 * 3600      # judge を回す間隔 [s]（CCG の定期セーフティネットと同じ 4h。
                                    # 放電は持続性で即時性は不要。アボート連動はしない＝純粋に周期実行）
IP_JUDGE_WINDOW_H   = 24            # 判定窓 = 直近この時間 [h]
IP_JUDGE_INTERVAL   = 300           # judge の取得間隔 [s]
IP_MODELS_FILE      = os.path.join(HERE, "ip_models.json")           # 固定モデル方式用
IP_MODELS_ROLLING_FILE = os.path.join(HERE, "ip_models_rolling.json")  # ローリング方式用（毎サイクル作り直す）
IP_JUDGE_STATE_FILE = os.path.join(HERE, "ip_judge_state.json")
IP_JUDGE_COUNTS_FILE = os.path.join(HERE, "ip_judge_counts.json")  # sev3 の累積カウント（持続性）
IP_JUDGE_HISTORY_FILE = os.path.join(HERE, "ip_judge_history.json")  # カードのカウント推移プロット用（PVごと履歴）
IP_HISTORY_MAX      = 30            # 履歴に残す judge サイクル数（カウントプロットの横軸長）
_ip_judge_state = {"last_run": datetime.datetime(2000, 1, 1), "warned_no_model": False}
_ip_judge_lock = threading.Lock()

# ── 温度計異常検知を検知サイクルに相乗りさせる設定（temp_detector/ サブパッケージ）──
#   温度は CCG 式ローリング基準（実行のたびに直近数日を学習）なので、事前の学習ファイルは不要。
#   詳細は temp_detector/temp_headless.py 参照。ここでは run_once を定期的に呼ぶだけ。
TEMP_JUDGE_ENABLE     = True
TEMP_JUDGE_EVERY_SEC  = 4 * 3600      # judge を回す間隔 [s]（IP と同じ 4h。温度は緩慢で即時性不要）
TEMP_JUDGE_HOURS      = 24            # 判定窓 = 直近この時間 [h]
TEMP_JUDGE_INTERVAL   = 300           # judge の取得間隔 [s]
TEMP_REF_LAST_DAYS    = 5.0           # ローリング基準: 何日前まで
TEMP_REF_DAYS         = 3.0           # ローリング基準: 期間の長さ（既定 8〜5日前）
TEMP_DIR              = os.path.join(HERE, "temp_detector")

# ── 機器劣化検知（temp_equipment.py。センサ故障ではなく測定対象の熱結合の劣化）を
#   検知サイクルに相乗りさせる設定。temp_detector/ を共用するがロジックは独立
#   （温度計センサ判定=temp_judge とは別の判定軸）。
#   IPと同じく固定モデル方式（運用者が明示的に learn したモデルをそのまま使い続ける）で、
#   機器の熱結合特性は年単位でしか動かないため、判定間隔は既定で1日ごとと大幅に緩め
#   （CCG/IP/温度計センサの4hより低頻度＝実機負荷を抑える）。learn 済みモデルが無いリングは
#   run_periodic_judge 側で自動スキップされる（エラーにはならない）。
EQUIPMENT_JUDGE_ENABLE     = True
EQUIPMENT_JUDGE_EVERY_SEC  = 24 * 3600      # judge を回す間隔[s]（既定1日。機器劣化は緩慢で即時性不要）
EQUIPMENT_JUDGE_HOURS      = 24             # 判定窓 = 直近この時間[h]
EQUIPMENT_JUDGE_INTERVAL   = 300            # judge の取得間隔[s]
_equipment_judge_state = {"last_run": datetime.datetime(2000, 1, 1), "warned_missing": False}
_equipment_judge_lock = threading.Lock()

# ── 冷却水流量計異常検知（flow_detector/。センサ自身の異常のみ検知。実際の流量低下は
#   別のアラームシステムが検知するため対象外＝ユーザ確認済み）を検知サイクルに相乗りさせる設定。
#   ビーム電流と無関係の機器で、直近窓だけを固定閾値で判定する設計（CCG式ローリング基準も
#   固定モデル学習も不要。詳細は flow_detector/flow_judge.py 参照）なので、他の相乗りより
#   さらに単純。判定間隔はCCG/IP/温度計センサと同じ既定4h。
FLOW_JUDGE_ENABLE     = True
FLOW_JUDGE_EVERY_SEC  = 4 * 3600      # judge を回す間隔[s]（CCG/IP/温度計センサと同じ4h）
FLOW_JUDGE_HOURS      = 24            # 判定窓 = 直近この時間[h]
FLOW_JUDGE_INTERVAL   = 30            # judge の取得間隔[s]（flow_fetch.DEFAULT_INTERVAL と同じ既定値）
FLOW_DIR              = os.path.join(HERE, "flow_detector")
_flow_judge_state = {"last_run": datetime.datetime(2000, 1, 1), "warned_missing": False}
_flow_judge_lock = threading.Lock()

# ── 自プロセスのCPU/メモリ使用量を定期的にログへ記録する（実機でメモリがサイクルを重ねる
#   たびに少しずつ増えていく現象が観測されたため、実態を長期間追えるようにする診断機能）。
#   legacy/ のCCG本体が毎サイクルKerasモデルを再読込しており、TensorFlowのメモリアロケータが
#   clear_session()後もメモリをOSに返さない既知の特性があるため、増加が頭打ちになるか
#   青天井かをこのログで判断できる（詳細はREADME第10章のトラブルシューティング表参照）。
RESOURCE_LOG_FILE = os.path.join(HERE, "detector_resource_log.csv")
RESOURCE_LOG_INTERVAL_SEC = int(os.environ.get("RESOURCE_LOG_INTERVAL_SEC", 600))  # 既定10分おき
RESOURCE_LOG_MAX_BYTES = 5 * 1024 * 1024   # このサイズを超えたら古い方から間引く（既定5MB）
RESOURCE_LOG_KEEP_LINES = 20000            # 間引き後に残す行数（既定10分間隔なら約139日分）
_resource_log_state = {"last_run": datetime.datetime(2000, 1, 1)}
_resource_log_lock = threading.Lock()
_proc_start_time = time.time()
try:
    import sysload as _sysload
    _self_sampler = _sysload.ProcSampler(pid=os.getpid())
    _self_sampler.sample()   # 基準取り（1回目はcpu_percentがNoneになる）
except Exception:
    _sysload = None
    _self_sampler = None


def _trim_resource_log_if_large():
    """RESOURCE_LOG_FILE が RESOURCE_LOG_MAX_BYTES を超えたら、直近 RESOURCE_LOG_KEEP_LINES 行
    だけ残して間引く（無限に肥大化させないため。長期間の推移を見るという目的自体は、間引き後も
    直近139日分程度残るので実用上問題ない）。サイズチェックは軽い（os.stat のみ）ので毎回呼んで
    よく、実際にファイル全体を読み直すのはサイズ超過時だけ。"""
    try:
        if os.path.getsize(RESOURCE_LOG_FILE) <= RESOURCE_LOG_MAX_BYTES:
            return
    except OSError:
        return
    try:
        with open(RESOURCE_LOG_FILE, encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) <= 1:
            return
        header, body = lines[0], lines[1:]
        trimmed = [header] + body[-RESOURCE_LOG_KEEP_LINES:]
        tmp = RESOURCE_LOG_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(trimmed)
        os.replace(tmp, RESOURCE_LOG_FILE)   # 原子的置換（読み取り中のツールが壊れた内容を見ない）
        print("[resource_log] %d行 → 直近%d行に間引きました" % (len(body), len(trimmed) - 1), flush=True)
    except Exception as ex:
        print("[resource_log] 間引き失敗（続行）: %s" % ex, flush=True)


RESOURCE_LOG_HEADER = "timestamp,elapsed_sec,cpu_percent,rss_mb,mem_percent,nproc\n"
_resource_log_migrated = {"done": False}


def _migrate_resource_log_header_if_needed():
    """旧形式（mem_percent列が無い5列版）のログファイルを、新形式（6列）に1回だけ移行する。
    既存行はmem_percentを空欄で埋めて列数を揃える（当時のシステム全体メモリ量が分からず
    復元はできないが、以後の行からは記録される）。プロセス起動ごとに1回だけ試みる。"""
    if _resource_log_migrated["done"]:
        return
    _resource_log_migrated["done"] = True
    if not os.path.isfile(RESOURCE_LOG_FILE):
        return
    try:
        with open(RESOURCE_LOG_FILE, encoding="utf-8") as f:
            lines = f.readlines()
        if not lines or lines[0] == RESOURCE_LOG_HEADER:
            return   # 空 or 既に新形式
        migrated = [RESOURCE_LOG_HEADER]
        for line in lines[1:]:
            parts = line.rstrip("\n").split(",")
            if len(parts) == 5:   # 旧形式: timestamp,elapsed_sec,cpu_percent,rss_mb,nproc
                ts, el, cpu, rss, nproc = parts
                migrated.append("%s,%s,%s,%s,,%s\n" % (ts, el, cpu, rss, nproc))
            else:
                migrated.append(line)   # 想定外の形はそのまま残す（読み手側で無視される）
        tmp = RESOURCE_LOG_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(migrated)
        os.replace(tmp, RESOURCE_LOG_FILE)
        print("[resource_log] 旧形式ログ(5列)をmem_percent列付きの新形式(6列)に移行しました", flush=True)
    except Exception as ex:
        print("[resource_log] 旧形式ログの移行に失敗（続行、新形式で追記します）: %s" % ex, flush=True)


def log_resource_usage(force=False):
    """自プロセス（detector_headless.py）のCPU%・RSSメモリ・システム全体に対するメモリ占有率を
    CSVに1行追記する（RESOURCE_LOG_INTERVAL_SEC おき。--watch/定期ループの内側から毎分呼ばれる
    想定で、期限が来ていなければ即return＝軽い）。mem_percent は「他ユーザーに迷惑をかけていないか」
    の目安として、絶対MB数よりサーバー間で比較しやすいように追加した。"""
    if _self_sampler is None:
        return
    now = datetime.datetime.now()
    due = (now - _resource_log_state["last_run"]).total_seconds() >= RESOURCE_LOG_INTERVAL_SEC
    if not (force or due):
        return
    if not _resource_log_lock.acquire(blocking=False):
        return   # 前回の書き込みがまだ終わっていない（通常起こらない）
    try:
        _migrate_resource_log_header_if_needed()
        _resource_log_state["last_run"] = now
        cpu, rss, nproc = _self_sampler.sample()
        mem_pct = None
        if _sysload is not None:
            try:
                mem = _sysload.meminfo()
                if mem:
                    mem_pct = 100.0 * rss / mem[0]
            except Exception:
                mem_pct = None
        is_new = not os.path.isfile(RESOURCE_LOG_FILE)
        with open(RESOURCE_LOG_FILE, "a", encoding="utf-8") as f:
            if is_new:
                f.write(RESOURCE_LOG_HEADER)
            f.write("%s,%d,%s,%.1f,%s,%d\n" % (
                now.strftime("%Y-%m-%d %H:%M:%S"),
                int(time.time() - _proc_start_time),
                ("%.1f" % cpu) if cpu is not None else "",
                rss,
                ("%.1f" % mem_pct) if mem_pct is not None else "",
                nproc))
        _trim_resource_log_if_large()
    except Exception as ex:
        print("[resource_log] 書き込み失敗（続行）: %s" % ex, flush=True)
    finally:
        _resource_log_lock.release()

# ── 検知サイクル内の段階分散（CCG→IP→LER温度→HER温度）──
#   4hごとの定期チェックで CCG(LER+HER)・IP・温度計(LER・HER)が同時に kblogrd/EPICS に
#   アクセスすると負荷が集中するため、各段階の間に待機を挟んで分散する。
#   watch_aborts(実機推奨モード)・loop_interval(単純ループ)の両方に適用。
STAGE_STAGGER_SEC = 5 * 60   # 各段階の間の待機[s]（既定5分。0にすれば従来どおり無待機）
_temp_judge_state = {"last_run": datetime.datetime(2000, 1, 1), "warned_missing": False}
_temp_judge_lock = threading.Lock()

# 各リングの側室リスト（.sh 名と一致。112p の self.{LER,HER}_CCG_List 相当）
CCG_LIST = {
    "LER": ["LERD%02dCCG" % i for i in range(1, 13)],
    "HER": ["HERD%02dCCG" % i for i in range(1, 13)],
}

# CCG 数（Get_Fit_* / Get_DIF_* に渡る）。112p の self.{LER,HER}_CCG_n と同じく
# 「側室ごと(D01〜D12)のCCG数の配列」。PVリストの各側室の長さ('none'込み)から作る。
CCG_N = {
    "LER": [len(_LER_PV[i]) for i in range(12)],
    "HER": [len(_HER_PV[i]) for i in range(12)],
}

# ── 3. 判定パイプライン（Main_Command_LER/HER の self 非依存部分を移植）──────

def run_check(ring, abort_timing):
    """1 リング分の判定を実行し、結果を蓄積ファイルに保存する。"""
    cfg = CONFIG
    List_Para = CCG_LIST[ring]
    CCG_n = CCG_N[ring]
    if not CCG_n or len(CCG_n) != 12:
        raise RuntimeError("CCG_N['%s'] が取得できていません（PVリスト取得を確認）。" % ring)

    # (a) 日付範囲とビーム有無
    #   No_Beam=1: ビームなし(シャットダウン中等) / 0: ビームあり
    #   Define_Date_Range が 'No_STD_Abort' を返す＝基準期間にアボートが無く Tail 基準が
    #   作れない。これはエラーではなく No_STD_Abort=1 として扱い、Tail 解析を省いて続行する。
    No_Beam, err = det.Define_Date_Range(
        abort_timing, List_Para, cfg["Run_Mode"], cfg["Auto_Mode"],
        cfg["Cns_Mode"], cfg["Arun"], cfg["Hadv"], cfg["Last_Refd"], cfg["Ref_Pd"])
    No_STD_Abort = 0
    if err == "No_STD_Abort":
        No_STD_Abort = 1
    elif err != "none":
        print("[%s] Define_Date_Range: %s" % (ring, err))
        return
    # 現在状態（検知時刻・ビーム有無）を記録 → state_builder がヘッダ/実時刻フィルタに使う
    _record_status(ring, No_Beam, abort_timing)

    if No_Beam == 0:
        # ── ビームあり ─────────────────────────────────────────
        # (b) 基準データ Storage
        _, e = det.Get_Fit_STD_Strg(List_Para, cfg["Method"], cfg["Ref_Pd"], CCG_n)
        if e != "none":
            print("[%s] STD_Strg: %s" % (ring, e)); return
        # 基準にアボートがあったときだけ Tail 基準を取る（No_STD_Abort==0）
        if No_STD_Abort == 0:
            det.Get_Fit_STD_Tail(List_Para, cfg["Method"])

        # (c) 調査データ Storage（エラーでも return せず、後段で Error_fcs によりゲート）
        _, Error_fcs = det.Get_Fit_CHK_Strg(cfg["Method"], cfg["Check_Record_Name"],
                                            "CHK_Strg", List_Para, abort_timing, CCG_n)
        # 調査データ Tail（基準にアボートがあったときだけ）。'No Tail Data' なら Cn_Beam=1
        Cn_Beam = 0
        Error_fct = "none"
        if No_STD_Abort == 0:
            _, Error_fct = det.Get_Fit_CHK_Tail(cfg["Method"], cfg["Check_Record_Name"],
                                                "CHK_Tail", List_Para, abort_timing)
            if Error_fct == "No Tail Data":
                Cn_Beam = 1

        # (d) 差分＋判定（結果はここで蓄積ファイルに保存される）
        if Error_fcs == "none" and Error_fct == "none":
            # Storage も Tail も有り → 両方判定
            _, e = det.Get_DIF_Strg(List_Para, CCG_n)
            if e == "none":
                n = det.Find_Abnormal_Strg(cfg["Method"], "DIF_Strg", List_Para,
                        cfg["File_Save_Para"], cfg["Plot_Para"], abort_timing,
                        cfg["Class_Method"], cfg["Check_Record_Name"])
                print("[%s] Storage 異常 %s 件" % (ring, n))
            if No_STD_Abort == 0:
                _, e = det.Get_DIF_Tail(List_Para)
                if e == "none":
                    n = det.Find_Abnormal_Tail(cfg["Method"], "DIF_Tail", List_Para,
                            cfg["File_Save_Para"], cfg["Plot_Para"], abort_timing,
                            cfg["Class_Method"], cfg["Check_Record_Name"])
                    print("[%s] Tail 異常 %s 件" % (ring, n))
        elif Error_fcs == "none" and (Cn_Beam == 1 or No_STD_Abort == 1):
            # Storage のみ（今フィルに Tail データ無し or 基準にアボート無し）
            _, e = det.Get_DIF_Strg(List_Para, CCG_n)
            if e == "none":
                n = det.Find_Abnormal_Strg(cfg["Method"], "DIF_Strg", List_Para,
                        cfg["File_Save_Para"], cfg["Plot_Para"], abort_timing,
                        cfg["Class_Method"], cfg["Check_Record_Name"])
                print("[%s] Storage 異常 %s 件（Tailなし: Cn_Beam=%d No_STD_Abort=%d）"
                      % (ring, n, Cn_Beam, No_STD_Abort))
        else:
            print("[%s] CHK_Strg エラーのため判定スキップ: %s" % (ring, Error_fcs))
    else:
        # ── ビームなし（No-beam）─────────────────────────────────
        _, e = det.Get_Fit_STD_Strg_NB(List_Para, cfg["Method"], cfg["Ref_Pd"], CCG_n)
        if e != "none":
            print("[%s] STD_Strg_NB: %s（kblog データが無いかも）" % (ring, e)); return
        # CHK_NB はエラーでも return せず、Error_fcs でゲート（legacy と同じ）
        _, Error_fcs = det.Get_Fit_CHK_Strg_NB(cfg["Method"], cfg["Check_Record_Name"],
                                               "CHK_Strg", List_Para, abort_timing, CCG_n)
        if Error_fcs == "none":
            _, e = det.Get_DIF_Strg_NB(List_Para, CCG_n)
            if e == "none":
                det.Find_Abnormal_Strg_NB(cfg["Method"], "DIF_Strg", List_Para,
                    cfg["File_Save_Para"], cfg["Plot_Para"], abort_timing,
                    cfg["Class_Method"], cfg["Check_Record_Name"])
                det.Find_Abnormal_Tail_NB(cfg["Method"], "DIF_Tail", List_Para,
                    cfg["File_Save_Para"], cfg["Plot_Para"], abort_timing)
        else:
            print("[%s] CHK_Strg_NB エラー: %s" % (ring, Error_fcs))
        print("[%s] No-beam チェック完了" % ring)


def rebuild_json():
    """判定結果（蓄積ファイル）から dashboard_state.json を更新する。"""
    state = state_builder.build_state()
    import json
    with open(state_builder.OUT, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    print("dashboard_state.json 更新（異常 %d 件）" % len(state["anomalies"]))


def run_ip_judge(window_h=IP_JUDGE_WINDOW_H, end_override=None):
    """イオンポンプ放電電流 judge を両リング実行し ip_judge_state.json を書く。
    window_h: 判定窓の長さ[h]（既定 IP_JUDGE_WINDOW_H=24）。
    end_override: 'YYYYMMDDhhmmss' を渡すと、判定窓の終端をそこに固定する（既定は「今」）。
      過去の特定期間（例: 既知の放電があった日）を狙って確認したいときに使う。
      --ip-judge --hours/--end で CLI から指定できる（main() 参照）。
    IP_JUDGE_ROLLING=False（既定）: 固定モデル(ip_models.json)が無ければスキップ。
    IP_JUDGE_ROLLING=True（任意）: judge のたびに直近数日（既定 8〜5日前）から
      健全モデルを作り直してから判定する（CCG/温度計と同じローリング基準）。
      IP_MODELS_ROLLING_FILE は削除せず、ip_judge.learn() の「low-trust のポンプは
      前回の良いモデルを保持する」マージ機構に任せる（3日程度の短い基準窓では圧力レンジ
      不足でtrust落ちしやすいため、削除して毎回作り直すと温度計と違いむしろ悪化する）。
      実機確認の結果、この短さでは sev3 を見逃す事例が出たため既定では無効化している。
    各リングは独立に try（片方失敗でも続行）。結果はリング結果 dict のリスト [{LER}, {HER}]
    として保存（state_builder が読む）。
    """
    if not IP_JUDGE_ENABLE:
        return
    import json
    if not IP_JUDGE_ROLLING and not os.path.isfile(IP_MODELS_FILE):
        if not _ip_judge_state["warned_no_model"]:
            print("[ip_judge] %s が無いためスキップ。先に一度 learn してください:\n"
                  "  python ip_judge.py learn LER <健全開始> <健全終了> --interval 300 --robust --out ip_models.json\n"
                  "  python ip_judge.py learn HER <健全開始> <健全終了> --interval 300 --robust --out ip_models.json"
                  % os.path.basename(IP_MODELS_FILE), flush=True)
            _ip_judge_state["warned_no_model"] = True
        return
    try:
        import ip_judge
    except Exception as ex:
        print("[ip_judge] import 失敗（実機で確認）: %s" % ex, flush=True)
        return

    if end_override:
        end = datetime.datetime.strptime(end_override, "%Y%m%d%H%M%S")
    else:
        end = datetime.datetime.now() - datetime.timedelta(minutes=CHK_LAG_MIN)
    start = end - datetime.timedelta(hours=window_h)
    s = start.strftime("%Y%m%d%H%M%S")
    e = end.strftime("%Y%m%d%H%M%S")

    models_path = IP_MODELS_FILE
    if IP_JUDGE_ROLLING:
        models_path = IP_MODELS_ROLLING_FILE
        # 前回分と自然にマージさせる（削除しない）。理由: IP のフィット信頼度(trust)は
        # 学習窓内の圧力レンジ十分性（logP レンジ≥min_logp_range）に依存するため、3日間の
        # 短い基準窓だと、たまたま変動の少ない期間に当たると本来良い相関のポンプまで
        # low-trust になってしまう。ip_judge.learn() は「low-trust のポンプは前回の良い
        # モデルを保持する」マージ機構を元から持っており、これがまさにこの状況の耐性策
        # なので、ここで削除して無効化しない（削除すると温度計とは違いむしろ悪化する）。
        ref_end = end - datetime.timedelta(days=IP_REF_LAST_DAYS)
        ref_start = ref_end - datetime.timedelta(days=IP_REF_DAYS)
        rs, re_ = ref_start.strftime("%Y%m%d%H%M%S"), ref_end.strftime("%Y%m%d%H%M%S")
        for ring in ("LER", "HER"):
            try:
                ip_judge.learn(ring, rs, re_, interval_sec=IP_JUDGE_INTERVAL,
                               out_path=models_path, robust=1)
            except Exception as ex:
                print("[ip_judge] %s ローリング基準学習失敗（このリングは前回相当の判定精度に低下）: %s"
                      % (ring, ex), flush=True)
        print("[ip_judge] ローリング基準 %s〜%s（%g日前まで×%g日）学習完了"
              % (rs, re_, IP_REF_LAST_DAYS, IP_REF_DAYS), flush=True)

    results = []
    for ring in ("LER", "HER"):
        try:
            res = ip_judge.judge(ring, s, e, interval_sec=IP_JUDGE_INTERVAL,
                                 models_path=models_path)
            results.append(res)
            sm = res.get("summary", {})
            print("[ip_judge] %s sev3=%s sev2=%s sev1=%s [acute=%s chronic=%s]"
                  % (ring, sm.get("sev3"), sm.get("sev2"), sm.get("sev1"),
                     sm.get("acute"), sm.get("chronic")), flush=True)
        except Exception as ex:
            print("[ip_judge] %s 判定失敗: %s" % (ring, ex), flush=True)

    # sev3 の累積カウント（CCG 同様、持続して出るものだけを表示するため）。
    # sev3 のサイクルで +1、そうでなければ -1（下限0）。ヒステリシスを持たせる。
    try:
        counts = json.load(open(IP_JUDGE_COUNTS_FILE, encoding="utf-8")) \
                 if os.path.isfile(IP_JUDGE_COUNTS_FILE) else {}
    except Exception:
        counts = {}
    for res in results:
        ring = res.get("ring")
        rc = counts.setdefault(ring, {})
        sev3_pvs = {p["pv"] for p in res.get("pumps", []) if p.get("severity", 0) >= 3}
        for pv in set(rc) | sev3_pvs:
            rc[pv] = min(99, rc.get(pv, 0) + 1) if pv in sev3_pvs else max(0, rc.get(pv, 0) - 1)
            if rc[pv] == 0:
                del rc[pv]
        for p in res.get("pumps", []):
            p["count"] = rc.get(p["pv"], 0)   # 表示側の累積ゲートに使う
    try:
        with open(IP_JUDGE_COUNTS_FILE, "w", encoding="utf-8") as f:
            json.dump(counts, f, ensure_ascii=False, indent=1)
    except Exception as ex:
        print("[ip_judge] カウント保存失敗: %s" % ex, flush=True)

    # カウント推移プロット用の履歴（PVごとに各 judge サイクルの累積カウントを追記）。
    # 表示は state_builder 側でゲート(sev3+count)した PV のみ使う。ここでは現在カウント>0 の
    # PV をすべて IP_HISTORY_MAX 件まで保持し、0 に戻った PV は履歴ごと忘れる（肥大化防止）。
    try:
        hist = json.load(open(IP_JUDGE_HISTORY_FILE, encoding="utf-8")) \
               if os.path.isfile(IP_JUDGE_HISTORY_FILE) else {}
    except Exception:
        hist = {}
    for ring in (r.get("ring") for r in results):
        rc = counts.get(ring, {})
        rh = hist.setdefault(ring, {})
        for pv in set(rh) | set(rc):                  # 既存履歴 ∪ 現在カウント有り
            seq = rh.get(pv, [])
            seq.append(int(rc.get(pv, 0)))
            rh[pv] = seq[-IP_HISTORY_MAX:]
            if rc.get(pv, 0) == 0 and not any(rh[pv]):  # ずっと 0 なら忘れる
                del rh[pv]
    try:
        with open(IP_JUDGE_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=1)
    except Exception as ex:
        print("[ip_judge] 履歴保存失敗: %s" % ex, flush=True)

    if results:
        try:
            with open(IP_JUDGE_STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            print("[ip_judge] %s を更新（窓 %s〜%s）"
                  % (os.path.basename(IP_JUDGE_STATE_FILE), s, e), flush=True)
        except Exception as ex:
            print("[ip_judge] 保存失敗: %s" % ex, flush=True)


def _maybe_run_ip_judge(force=False, window_h=None, end_override=None):
    """前回から IP_JUDGE_EVERY_SEC 以上経っていれば judge を実行（多重起動はロックで防止）。
    検知ループから 60s ごと等に呼ばれる想定。重い取得を別スレッドで回しても安全。
    window_h/end_override: 手動確認用に判定窓を明示指定したいとき（--ip-judge 経由）。"""
    if not IP_JUDGE_ENABLE:
        return
    now = datetime.datetime.now()
    due = (now - _ip_judge_state["last_run"]).total_seconds() >= IP_JUDGE_EVERY_SEC
    if not (force or due):
        return
    if not _ip_judge_lock.acquire(blocking=False):
        return   # 前回の judge がまだ走っている
    _ip_judge_state["last_run"] = now
    try:
        run_ip_judge(window_h=window_h or IP_JUDGE_WINDOW_H, end_override=end_override)
        rebuild_json()   # ip_judge_state.json を dashboard_state.json に反映
    finally:
        _ip_judge_lock.release()


def run_temp_judge():
    """温度計異常検知を両リング実行し temp_detector/temp_dashboard_state.json を書く。
    temp_detector/ は自己完結パッケージ（IP/CCG の判定コードには依存しない）なので、
    実行時に sys.path へ足して独立に import する。失敗してもメイン検知は止めない。"""
    if not TEMP_JUDGE_ENABLE:
        return
    if not os.path.isdir(TEMP_DIR):
        if not _temp_judge_state["warned_missing"]:
            print("[temp_judge] %s が無いためスキップ。" % TEMP_DIR, flush=True)
            _temp_judge_state["warned_missing"] = True
        return
    if TEMP_DIR not in sys.path:
        sys.path.insert(0, TEMP_DIR)
    try:
        import temp_headless
    except Exception as ex:
        print("[temp_judge] import 失敗（実機で確認）: %s" % ex, flush=True)
        return
    try:
        temp_headless.run_once(hours=TEMP_JUDGE_HOURS, interval_sec=TEMP_JUDGE_INTERVAL,
                               ref_last_days=TEMP_REF_LAST_DAYS, ref_days=TEMP_REF_DAYS,
                               stagger_sec=STAGE_STAGGER_SEC)
    except Exception as ex:
        print("[temp_judge] 判定失敗: %s" % ex, flush=True)


def _maybe_run_temp_judge(force=False):
    """前回から TEMP_JUDGE_EVERY_SEC 以上経っていれば温度計 judge を実行（IP と同じ相乗り方式）。"""
    if not TEMP_JUDGE_ENABLE:
        return
    now = datetime.datetime.now()
    due = (now - _temp_judge_state["last_run"]).total_seconds() >= TEMP_JUDGE_EVERY_SEC
    if not (force or due):
        return
    if not _temp_judge_lock.acquire(blocking=False):
        return   # 前回の judge がまだ走っている
    _temp_judge_state["last_run"] = now
    try:
        run_temp_judge()
    finally:
        _temp_judge_lock.release()


def run_equipment_judge():
    """機器劣化検知（temp_equipment.py）を学習済み全リングまとめて実行し
    temp_detector/temp_equipment_state.json を書く。temp_judge と同じく temp_detector/ は
    自己完結パッケージなので独立に import する。失敗してもメイン検知は止めない。
    learn されていないリングは temp_equipment.run_periodic_judge 側で自動スキップされる。"""
    if not EQUIPMENT_JUDGE_ENABLE:
        return
    if not os.path.isdir(TEMP_DIR):
        if not _equipment_judge_state["warned_missing"]:
            print("[equipment_judge] %s が無いためスキップ。" % TEMP_DIR, flush=True)
            _equipment_judge_state["warned_missing"] = True
        return
    if TEMP_DIR not in sys.path:
        sys.path.insert(0, TEMP_DIR)
    try:
        import temp_equipment
    except Exception as ex:
        print("[equipment_judge] import 失敗（実機で確認）: %s" % ex, flush=True)
        return
    try:
        temp_equipment.run_periodic_judge(hours=EQUIPMENT_JUDGE_HOURS,
                                          interval_sec=EQUIPMENT_JUDGE_INTERVAL)
    except Exception as ex:
        print("[equipment_judge] 判定失敗: %s" % ex, flush=True)


def _maybe_run_equipment_judge(force=False):
    """前回から EQUIPMENT_JUDGE_EVERY_SEC 以上経っていれば機器劣化 judge を実行
    （IP/温度計センサと同じ相乗り方式。既定は1日ごと）。"""
    if not EQUIPMENT_JUDGE_ENABLE:
        return
    now = datetime.datetime.now()
    due = (now - _equipment_judge_state["last_run"]).total_seconds() >= EQUIPMENT_JUDGE_EVERY_SEC
    if not (force or due):
        return
    if not _equipment_judge_lock.acquire(blocking=False):
        return   # 前回の judge がまだ走っている
    _equipment_judge_state["last_run"] = now
    try:
        run_equipment_judge()
    finally:
        _equipment_judge_lock.release()


def run_flow_judge():
    """冷却水流量計異常検知（flow_detector/）を実行し flow_detector/flow_dashboard_state.json を書く。
    flow_detector/ は自己完結パッケージ（他の判定コードに依存しない。ビーム電流も使わない）
    なので、実行時に sys.path へ足して独立に import する。失敗してもメイン検知は止めない。"""
    if not FLOW_JUDGE_ENABLE:
        return
    if not os.path.isdir(FLOW_DIR):
        if not _flow_judge_state["warned_missing"]:
            print("[flow_judge] %s が無いためスキップ。" % FLOW_DIR, flush=True)
            _flow_judge_state["warned_missing"] = True
        return
    if FLOW_DIR not in sys.path:
        sys.path.insert(0, FLOW_DIR)
    try:
        import flow_headless
    except Exception as ex:
        print("[flow_judge] import 失敗（実機で確認）: %s" % ex, flush=True)
        return
    try:
        flow_headless.run_once(hours=FLOW_JUDGE_HOURS, interval_sec=FLOW_JUDGE_INTERVAL)
    except Exception as ex:
        print("[flow_judge] 判定失敗: %s" % ex, flush=True)


def _maybe_run_flow_judge(force=False):
    """前回から FLOW_JUDGE_EVERY_SEC 以上経っていれば流量計 judge を実行
    （CCG/IP/温度計センサと同じ相乗り方式。既定は4hごと）。"""
    if not FLOW_JUDGE_ENABLE:
        return
    now = datetime.datetime.now()
    due = (now - _flow_judge_state["last_run"]).total_seconds() >= FLOW_JUDGE_EVERY_SEC
    if not (force or due):
        return
    if not _flow_judge_lock.acquire(blocking=False):
        return   # 前回の judge がまだ走っている
    _flow_judge_state["last_run"] = now
    try:
        run_flow_judge()
    finally:
        _flow_judge_lock.release()


# ── 4. 制御ループ ─────────────────────────────────────────────────────
# 引数なしの起動は「間隔ポーリング」。--watch は EPICS アボートトリガ版（112p の LERtriggerEvent
# 相当、epics.camonitor でアボート信号を待つ）で、定期チェックも併せて行う。

def _check_now(lag_min=CHK_LAG_MIN):
    """定期/--once チェック用の『現在時刻』文字列を返す。

    レガシーは調査期間の終端を (渡した時刻 + minit_advance) で決めるため、
    lag_min 分だけ過去にずらして終端を過去に固定する。これで全側室が完成済みの
    同一データを取得し、行数(時刻点数)が揃って Get_Fit_CHK_Strg の連結が成立する。
    """
    t = datetime.datetime.now() - datetime.timedelta(minutes=lag_min)
    return t.strftime("%Y-%m-%d %H:%M:%S")


def _run_ring(ring, now):
    """1リング分を実行し、所要時間を表示して JSON を更新する。"""
    t0 = time.time()
    print("[%s] チェック開始 %s ..." % (ring, now), flush=True)
    try:
        run_check(ring, now)
    except Exception as ex:
        # 完全なトレースバックを出す（chr() 例外などの発生箇所を特定するため）
        import traceback
        print("[%s] run_check 例外: %s" % (ring, ex), flush=True)
        print("---- トレースバック（ここから）----", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        print("---- トレースバック（ここまで）----", flush=True)
    rebuild_json()  # このリングまでの結果で dashboard_state.json を更新
    print("[%s] 完了（%.0f 秒）" % (ring, time.time() - t0), flush=True)


# アボートPV（実機の Channel Access）。アボート時にこれが非0になる。
ABORT_PV = {"LER": "CGLSAFE:MR:ABORT", "HER": "CGHSAFE:MR:ABORT"}


def watch_aborts(delay_min=3, debounce_min=30, interval_h=4):
    """EPICS のアボートPVを監視し、アボート時に delay_min 分待ってから検知を走らせる。
    あわせて interval_h ごとの定期チェックも行う（アボートが無くても最低 interval_h に1回）。
    末次プログラムの Abt Trg 自動モードのヘッドレス版（3分待ち・30分デバウンス）。"""
    try:
        import epics
    except Exception as ex:
        print("epics モジュールが必要です（実機のみ）: %s" % ex)
        return

    st = {ring: {"first": True, "last_run": datetime.datetime(2000, 1, 1)}
          for ring in ABORT_PV}
    run_lock = threading.Lock()   # LER/HER の検知を直列化（競合防止）

    def do_check(ring, when):
        with run_lock:
            now = when.strftime("%Y-%m-%d %H:%M:%S")
            _run_ring(ring, now)

    def make_cb(ring):
        def cb(pvname=None, value=None, **kw):
            s = st[ring]
            if s["first"]:                 # 接続時の初回コールは無視（legacy と同じ）
                s["first"] = False
                return
            if not value:                  # 0 に戻った等は無視
                return
            now = datetime.datetime.now()
            if (now - s["last_run"]).total_seconds() < debounce_min * 60:
                print("[%s] アボート受信（前回から %d 分未満のため抑制）"
                      % (ring, debounce_min), flush=True)
                return
            s["last_run"] = now
            print("[%s] アボート受信 → %d 分後に解析（Tailデータ待ち）"
                  % (ring, delay_min), flush=True)
            t = threading.Timer(delay_min * 60, do_check, args=(ring, now))
            t.daemon = True
            t.start()
        return cb

    pvs = {ring: epics.PV(pv, callback=make_cb(ring))
           for ring, pv in ABORT_PV.items()}   # noqa: F841 (参照保持のため束ねる)

    print("アボートトリガ監視を開始", flush=True)
    print("  LER: %s / HER: %s" % (ABORT_PV["LER"], ABORT_PV["HER"]), flush=True)
    print("  アボート後 %d 分で解析、前回から %d 分未満は抑制、最低 %d 時間ごとに定期チェック。"
          % (delay_min, debounce_min, interval_h), flush=True)
    print("  Ctrl-C で停止。", flush=True)
    try:
        while True:
            time.sleep(60)
            log_resource_usage()   # 期限（既定10分）が来ていなければ即return（軽い）
            # 定期セーフティネット: アボートが無くても interval_h ごとに走らせる
            now = datetime.datetime.now()
            for ring in ABORT_PV:
                if (now - st[ring]["last_run"]).total_seconds() >= interval_h * 3600:
                    st[ring]["last_run"] = now
                    # 終端を過去に固定して側室間の行数ずれを防ぐ（アボート経路は対象外）
                    when = now - datetime.timedelta(minutes=CHK_LAG_MIN)
                    threading.Thread(target=do_check, args=(ring, when),
                                     daemon=True).start()
            # イオンポンプ/温度計/機器劣化/流量計 judge を STAGE_STAGGER_SEC 刻みで分散起動。
            # Timer/Thread の生成自体にもコストがある（このループは毎分回る）ため、
            # 実行期限が来ているものだけスレッドを立てる（期限チェックは _maybe_run_* 内でも
            # 再度行われるので二重に安全）。
            def _due(state, every_sec):
                return (now - state["last_run"]).total_seconds() >= every_sec
            stage = 1
            for maybe_fn, state, every in (
                    (_maybe_run_ip_judge, _ip_judge_state, IP_JUDGE_EVERY_SEC),
                    (_maybe_run_temp_judge, _temp_judge_state, TEMP_JUDGE_EVERY_SEC),
                    (_maybe_run_equipment_judge, _equipment_judge_state, EQUIPMENT_JUDGE_EVERY_SEC),
                    (_maybe_run_flow_judge, _flow_judge_state, FLOW_JUDGE_EVERY_SEC)):
                if _due(state, every):
                    threading.Timer(STAGE_STAGGER_SEC * stage,
                                    lambda fn=maybe_fn: threading.Thread(
                                        target=fn, daemon=True).start()).start()
                    stage += 1   # 期限が来ているものだけを詰めて段階分散（無駄な待ち時間を作らない）
    except KeyboardInterrupt:
        print("\n監視を停止しました")


def loop_interval(interval_sec=4 * 3600):
    print("detector_headless 起動（間隔 %d 秒ごとにチェック、段階間 %ds 待機）"
          % (interval_sec, STAGE_STAGGER_SEC))
    while True:
        now = _check_now()
        log_resource_usage()   # 期限（既定10分）が来ていなければ即return（軽い）
        for ring in ("LER", "HER"):
            _run_ring(ring, now)   # リングごとに JSON も更新
        if STAGE_STAGGER_SEC > 0:
            time.sleep(STAGE_STAGGER_SEC)   # CCG → IP の間の負荷分散
        _maybe_run_ip_judge()      # イオンポンプ judge も相乗り（間隔は IP_JUDGE_EVERY_SEC）
        if STAGE_STAGGER_SEC > 0:
            time.sleep(STAGE_STAGGER_SEC)   # IP → 温度計(LER) の間の負荷分散
        _maybe_run_temp_judge()    # 温度計 judge も相乗り（間隔は TEMP_JUDGE_EVERY_SEC。
                                   # LER→HER の間も内部で STAGE_STAGGER_SEC 待機する）
        if STAGE_STAGGER_SEC > 0:
            time.sleep(STAGE_STAGGER_SEC)   # 温度計 → 機器劣化 の間の負荷分散
        _maybe_run_equipment_judge()  # 機器劣化 judge も相乗り（間隔は EQUIPMENT_JUDGE_EVERY_SEC、既定1日）
        if STAGE_STAGGER_SEC > 0:
            time.sleep(STAGE_STAGGER_SEC)   # 機器劣化 → 流量計 の間の負荷分散
        _maybe_run_flow_judge()    # 流量計 judge も相乗り（間隔は FLOW_JUDGE_EVERY_SEC、既定4h）
        time.sleep(interval_sec)


if __name__ == "__main__":
    # 二重起動防止（共用サーバーで検知を同時に複数走らせない）
    try:
        import singleton
        _lock = os.path.join(HERE, ".detector.lock")
        if not singleton.guard(_lock, "detector_headless.py", "検知プログラム"):
            sys.exit(1)
    except SystemExit:
        raise
    except Exception:
        pass

    #   --once     1回だけ検知して終了
    #   --ip-judge イオンポンプ judge だけ1回実行（ip_judge_state.json 更新・初回投入/テスト用）
    #              --hours N: 判定窓の長さ[h]（既定 IP_JUDGE_WINDOW_H=24）
    #              --end YYYYMMDDhhmmss: 判定窓の終端を指定（既定は「今」。過去の期間を狙う用）
    #              例: python detector_headless.py --ip-judge --hours 72
    #                  python detector_headless.py --ip-judge --end 20260620000000 --hours 48
    #   --temp-judge 温度計 judge だけ1回実行（temp_dashboard_state.json 更新・初回投入/テスト用）
    #   --equipment-judge 機器劣化 judge だけ1回実行（temp_equipment_state.json 更新・初回投入/テスト用。
    #              learn 済みモデルが無いリングは自動スキップ。手動テストなら
    #              temp_equipment.py judge-all でも同じことができる）
    #   --flow-judge 冷却水流量計 judge だけ1回実行（flow_dashboard_state.json 更新・初回投入/テスト用。
    #              ビーム電流と無関係・直近窓だけの判定なので learn 等の事前準備は不要）
    #   --watch    アボートPVを監視し、アボート時＋定期に検知（常駐・実機向け推奨）
    #   引数なし    単純な定期ループ（loop_interval）
    if "--ip-judge" in sys.argv:
        _wh = None
        if "--hours" in sys.argv:
            i = sys.argv.index("--hours")
            if i + 1 < len(sys.argv):
                try:
                    _wh = float(sys.argv[i + 1])
                except ValueError:
                    print("エラー: --hours の値が不正です: %r" % sys.argv[i + 1]); sys.exit(1)
        _end = None
        if "--end" in sys.argv:
            i = sys.argv.index("--end")
            if i + 1 < len(sys.argv):
                _end = sys.argv[i + 1]
                try:
                    datetime.datetime.strptime(_end, "%Y%m%d%H%M%S")
                except ValueError:
                    print("エラー: --end は YYYYMMDDhhmmss の14桁で指定してください: %r" % _end); sys.exit(1)
        _maybe_run_ip_judge(force=True, window_h=_wh, end_override=_end)
        print("=== --ip-judge 完了（窓 %sh, 終端 %s）==="
              % (_wh or IP_JUDGE_WINDOW_H, _end or "現在"), flush=True)
    elif "--temp-judge" in sys.argv:
        _maybe_run_temp_judge(force=True)
        print("=== --temp-judge 完了 ===", flush=True)
    elif "--equipment-judge" in sys.argv:
        _maybe_run_equipment_judge(force=True)
        print("=== --equipment-judge 完了 ===", flush=True)
    elif "--flow-judge" in sys.argv:
        _maybe_run_flow_judge(force=True)
        print("=== --flow-judge 完了 ===", flush=True)
    elif "--once" in sys.argv:
        now = _check_now()
        t_all = time.time()
        for ring in ("LER", "HER"):
            _run_ring(ring, now)   # リングごとに JSON 更新（片方終わればすぐ表示に反映）
        _maybe_run_ip_judge(force=True)        # イオンポンプ judge も1回（モデルがあれば）
        _maybe_run_temp_judge(force=True)      # 温度計 judge も1回
        _maybe_run_equipment_judge(force=True) # 機器劣化 judge も1回（learn済みリングがあれば）
        _maybe_run_flow_judge(force=True)      # 流量計 judge も1回
        print("=== --once 完了（合計 %.0f 秒）dashboard_state.json を更新しました ==="
              % (time.time() - t_all), flush=True)
    elif "--watch" in sys.argv:
        log_resource_usage(force=True)   # 起動直後の基準値（再起動のたびにログへ残る）
        watch_aborts()
    else:
        log_resource_usage(force=True)   # 起動直後の基準値（再起動のたびにログへ残る）
        loop_interval()
