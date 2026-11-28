"""팀원 C 담당: 저장된 90일 식단 실험 결과를 시각화한다.

프로젝트 최상위 폴더에서 실행:
    python -m experiments.compare_experiments

분석 순서:
  1) 팀원 B가 저장한 DQN 하이퍼파라미터 실험 5개를 비교한다.
  2) Double DQN 단독 그래프로 행동·체성분·보상을 상세 분석한다.
  3) 고정 식단, 대표 DQN, Double DQN 결과를 최종 비교한다.

이 코드는 AI를 재학습하거나 원본 실험 CSV를 수정하지 않는다.
CSV에는 학습 과정이 아닌, 학습 완료 후 90일간 평가한 결과가 저장되어 있다.
"""

import csv
from pathlib import Path

import config
from experiments.plot_results import calculate_metrics, read_log
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib import font_manager, rcParams
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / config.RESULTS_DIR
OUTPUT_DIR = PROJECT_ROOT / "docs" / "analysis"

# 실험 설정과 파일명은 팀원 B의 experiments/EpsilonDecy_lr_adj_rl.py를 따른다.
# 팀원 C가 설정을 변경한 것이 아니라, 기존 실험을 구분하기 위한 이름이다.
DQN_SETTINGS = {
    "Base": ("rl_base_lr1e-3_dec0.990.csv", 0.001, 0.990),
    "Fast decay": ("rl_fast_dec_lr1e-3_dec0.975.csv", 0.001, 0.975),
    "Slow decay": ("rl_slow_dec_lr1e-3_dec0.995.csv", 0.001, 0.995),
    "High LR": ("rl_high_lr_lr3e-3_dec0.992.csv", 0.003, 0.992),
    "Low LR": ("rl_low_lr_lr3e-4_dec0.992.csv", 0.0003, 0.992),
}

# DQN 5개 실험의 최종 평가 결과가 동일하므로 성능만으로 최적 조건을 구분할 수 없다.
# 따라서 팀원 B의 기본 설정 DQN을 대표 모델로 사용한다.
MAIN_EXPERIMENTS = {
    "Fixed diet": Path(config.BASELINE_LOG_PATH).name,
    "DQN (base)": DQN_SETTINGS["Base"][0],
    "Double DQN": "doubleDQN_log.csv",
}

MAIN_COLORS = {
    "Fixed diet": "#d97706",
    "DQN (base)": "#2563eb",
    "Double DQN": "#16a34a",
}
BAR_COLOR = "#4472a6"

# 화면에 표시할 실험명만 한국어로 바꾼다. 내부 파일명과 CSV 형식은 유지한다.
DQN_LABELS = {
    "Base": "기본 DQN",
    "Fast decay": "빠른 Epsilon 감소",
    "Slow decay": "느린 Epsilon 감소",
    "High LR": "높은 학습률",
    "Low LR": "낮은 학습률",
}
MAIN_LABELS = {
    "Fixed diet": "고정 식단",
    "DQN (base)": "기본 DQN",
    "Double DQN": "Double DQN",
}
ACTION_LABELS = {
    "strong_cut": "강한 감량",
    "moderate_cut": "일반 감량",
    "maintain": "유지",
    "refeed": "리피드",
}

# 아래 Epsilon 값은 팀원 B의 설정값으로 계산한 것으로, 실제 학습 기록이 아니다.
DQN_TRAINING_EPISODES = 300
EPSILON_START = 1.0
EPSILON_MIN = 0.05

SUMMARY_HEADER = [
    "experiment", "source_csv", "final_weight_kg", "weight_loss_kg",
    "final_lean_mass_kg", "lean_loss_kg", "final_fat_mass_kg",
    "fat_loss_kg", "final_bmr_kcal_day", "bmr_decrease_kcal_day",
    "total_intake_kcal", "total_reward",
    "action_0_days", "action_1_days", "action_2_days", "action_3_days",
]


def configure_korean_font():
    """그래프의 한글이 깨지지 않도록 사용 가능한 한글 글꼴을 선택한다."""
    # Windows는 맑은 고딕, macOS는 AppleGothic, Linux는 나눔/노토 글꼴을 우선 사용한다.
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = (
        "Malgun Gothic", "AppleGothic", "NanumGothic", "NanumSquare",
        "Noto Sans CJK KR", "UnDotum",
    )
    for font_name in candidates:
        if font_name in available:
            rcParams["font.family"] = font_name
            rcParams["axes.unicode_minus"] = False
            return
    print("안내: 한글 글꼴을 찾지 못했습니다. 그래프에서 한글이 깨질 수 있습니다.")


def load_csv(filename):
    """팀의 CSV를 읽고 기존 검증 함수와 평가 지표 계산 함수를 적용한다."""
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV: {path}")
    rows = read_log(path)  # config.LOG_COLUMNS 형식과 기록된 일수를 검증한다.
    return {
        "filename": filename,
        "rows": rows,
        "metrics": calculate_metrics(rows),
    }


def create_figure(width, height):
    """별도의 화면 창 없이 저장할 수 있는 그래프 객체를 만든다."""
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def save_figure(figure, filename):
    path = OUTPUT_DIR / filename
    figure.savefig(path, dpi=160, facecolor="white")
    figure.clear()
    return path


def summary_values(name, experiment, show_actions=True):
    metrics = experiment["metrics"]
    actions = (metrics["action_counts"] if show_actions
               else [""] * config.ACTION_DIM)
    return [
        name,
        experiment["filename"],
        round(metrics["final_weight"], 3),
        round(metrics["weight_loss"], 3),
        round(metrics["final_lean_mass"], 3),
        round(metrics["lean_loss"], 3),
        round(metrics["final_fat_mass"], 3),
        round(metrics["fat_loss"], 3),
        round(metrics["final_bmr"], 3),
        round(config.INIT_BMR - metrics["final_bmr"], 3),
        round(metrics["total_intake"], 3),
        round(metrics["total_reward"], 3),
        *actions,
    ]


def write_summary(filename, header, rows):
    path = OUTPUT_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def draw_bars(axis, labels, values, title, unit):
    """실험별 결과를 막대그래프로 표시하고 Y축을 0부터 시작한다."""
    axis.bar(range(len(labels)), values, color=BAR_COLOR, width=0.65)
    axis.set_xticks(range(len(labels)),
                    [DQN_LABELS.get(name, name) for name in labels],
                    rotation=17, ha="right")
    axis.set_title(title)
    axis.set_ylabel(unit)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    for position, value in enumerate(values):
        axis.annotate(f"{value:.2f}", (position, value),
                      xytext=(0, 4), textcoords="offset points",
                      ha="center", fontsize=8)
    upper = max(values) if values else 0
    axis.set_ylim(top=max(upper * 1.14, 1.0))


def plot_epsilon_decay():
    """팀원 B의 Epsilon 감소 설정을 계산해 표시한다. 실제 학습 기록은 아니다."""
    figure = create_figure(11, 5.8)
    axis = figure.subplots()
    episodes = list(range(1, DQN_TRAINING_EPISODES + 1))

    # 높은 학습률과 낮은 학습률은 Epsilon 감소율이 0.992로 같아 곡선이 겹친다.
    unique_decays = [
        (0.990, "기본 DQN (0.990)"),
        (0.975, "빠른 감소 (0.975)"),
        (0.995, "느린 감소 (0.995)"),
        (0.992, "높은·낮은 학습률 (0.992)"),
    ]
    for decay, label in unique_decays:
        # 팀원 B는 매 에피소드가 끝나 Epsilon을 갱신하기 전의 값을 기록한다.
        epsilons = [max(EPSILON_MIN, EPSILON_START * decay ** (ep - 1))
                    for ep in episodes]
        axis.plot(episodes, epsilons, label=label, linewidth=2)

    axis.axhline(EPSILON_MIN, color="#666666", linestyle="--",
                 linewidth=1, alpha=0.8, label="최소 탐색률: 0.05")
    axis.set(xlabel="학습 에피소드 (회)", ylabel="Epsilon (무작위 탐색 확률)",
             title="DQN 5개 조건의 Epsilon 감소 곡선",
             xlim=(1, DQN_TRAINING_EPISODES), ylim=(0, 1.03))
    axis.legend(fontsize=9)
    axis.grid(alpha=0.22)
    figure.suptitle("※ B의 설정값으로 계산한 곡선이며, 실제 학습 성능을 측정한 결과는 아님",
                    fontsize=10)
    return save_figure(figure, "01_dqn_epsilon_decay.png")


def plot_dqn_body_changes(experiments):
    """DQN 5개 실험의 최종 체중·지방량·제지방량 감소를 비교한다."""
    figure = create_figure(15, 5.5)
    axes = figure.subplots(1, 3)
    names = list(experiments)
    targets = [
        ("weight_loss", "체중 감소량", "감소량 (kg)"),
        ("fat_loss", "지방량 감소량", "감소량 (kg)"),
        ("lean_loss", "제지방량 감소량", "감소량 (kg)"),
    ]
    for axis, (metric, title, unit) in zip(axes, targets):
        values = [experiments[name]["metrics"][metric] for name in names]
        draw_bars(axis, names, values, title, unit)
    figure.suptitle("DQN 5개 실험의 최종 90일 평가 결과")
    return save_figure(figure, "02_dqn_body_changes.png")


def plot_dqn_reward_and_bmr(experiments):
    """최종 평가의 누적 보상과 초기 BMR 대비 감소량을 비교한다."""
    figure = create_figure(12, 5.5)
    axes = figure.subplots(1, 2)
    names = list(experiments)
    reward = [experiments[name]["metrics"]["total_reward"] for name in names]
    bmr_decrease = [config.INIT_BMR - experiments[name]["metrics"]["final_bmr"]
                    for name in names]
    draw_bars(axes[0], names, reward, "90일 누적 보상", "누적 보상 (점수)")
    draw_bars(axes[1], names, bmr_decrease, "기초대사량 감소량", "BMR 감소량 (kcal/일)")
    figure.suptitle("DQN 5개 실험의 누적 보상 및 기초대사량 비교")
    return save_figure(figure, "03_dqn_reward_bmr.png")


def compare_dqn_settings():
    """1단계: 팀원 B가 저장한 DQN 최종 평가 CSV 5개를 그대로 비교한다."""
    experiments = {}
    for name, (filename, learning_rate, epsilon_decay) in DQN_SETTINGS.items():
        experiments[name] = load_csv(filename)
        experiments[name]["learning_rate"] = learning_rate
        experiments[name]["epsilon_decay"] = epsilon_decay

    created = [
        plot_epsilon_decay(),
        plot_dqn_body_changes(experiments),
        plot_dqn_reward_and_bmr(experiments),
    ]
    rows = [
        [experiments[name]["learning_rate"],
         experiments[name]["epsilon_decay"],
         *summary_values(name, experiments[name])]
        for name in experiments
    ]
    created.append(write_summary(
        "04_dqn_settings_summary.csv",
        ["learning_rate", "epsilon_decay", *SUMMARY_HEADER], rows,
    ))

    # 평가 결과가 모두 같더라도 데이터를 변경하지 않고 그대로 반영한다.
    reference = experiments["Base"]["rows"]
    if all(experiments[name]["rows"] == reference for name in experiments):
        print("  참고: 저장된 DQN 5개 실험의 최종 평가 결과가 모두 같습니다.")
    return created


def metric_series(rows, column):
    """하루 단위 데이터를 가져오고 지방량과 누적 보상은 계산해 만든다."""
    if column == "fat_mass":
        return [row["weight"] - row["lean_mass"] for row in rows]
    if column == "cumulative_reward":
        total = 0.0
        values = []
        for row in rows:
            total += row["reward"]
            values.append(total)
        return values
    return [row[column] for row in rows]


def plot_three_diet_lines(experiments):
    """세 식단 방법의 90일 체성분 및 섭취 칼로리 변화를 비교한다."""
    figure = create_figure(14, 9.5)
    axes = figure.subplots(2, 3)
    panels = [
        ("weight", "체중 변화", "체중 (kg)"),
        ("lean_mass", "제지방량 변화", "제지방량 (kg)"),
        ("fat_mass", "지방량 변화 (체중 - 제지방량)", "지방량 (kg)"),
        ("bmr", "기초대사량 변화", "BMR (kcal/일)"),
        ("intake_kcal", "하루 섭취 칼로리 변화", "섭취 칼로리 (kcal/일)"),
        ("cumulative_reward", "누적 보상 변화", "누적 보상 (점수)"),
    ]
    for axis, (column, title, unit) in zip(axes.flat, panels):
        for name, experiment in experiments.items():
            rows = experiment["rows"]
            days = [row["day"] for row in rows]
            values = metric_series(rows, column)
            # 식단 섭취량은 하루 단위로 결정되는 이산적인 값이므로 계단형으로 표시한다.
            if column == "intake_kcal":
                axis.step(days, values, where="post", label=MAIN_LABELS[name],
                          color=MAIN_COLORS[name], linewidth=2)
            else:
                axis.plot(days, values, label=MAIN_LABELS[name],
                          color=MAIN_COLORS[name], linewidth=2)
        axis.set(title=title, xlabel="경과 일수 (일)", ylabel=unit,
                 xlim=(1, config.SIMULATION_DAYS))
        axis.grid(alpha=0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3)
    figure.suptitle("90일 식단 비교: 고정 식단 vs 기본 DQN vs Double DQN",
                    fontsize=14)
    return save_figure(figure, "08_three_diet_comparison.png")


def plot_rl_action_counts(experiments):
    """RL의 행동 선택 횟수만 비교한다. 고정 식단의 action=1은 식별용 값이다."""
    figure = create_figure(10, 5.8)
    axis = figure.subplots()
    bar_width = 0.36
    names = ["DQN (base)", "Double DQN"]
    for offset, name in [(-bar_width / 2, names[0]),
                         (bar_width / 2, names[1])]:
        counts = experiments[name]["metrics"]["action_counts"]
        axis.bar([index + offset for index in range(config.ACTION_DIM)],
                 counts, width=bar_width, label=MAIN_LABELS[name],
                 color=MAIN_COLORS[name])
    axis.set_xticks(
        range(config.ACTION_DIM),
        [ACTION_LABELS[config.ACTION_NAMES[index]]
         for index in range(config.ACTION_DIM)],
    )
    axis.set(title="DQN과 Double DQN의 90일 행동 선택 횟수",
             xlabel="선택한 식단 행동", ylabel="선택 횟수 (일)")
    axis.set_ylim(bottom=0)
    axis.legend()
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    return save_figure(figure, "14_rl_action_counts.png")


def plot_intake_step_detail(experiments):
    """실험 결과의 하루 단위 섭취량 변화를 계단형으로 크게 보여 준다."""
    figure = create_figure(12.5, 5.5)
    axis = figure.subplots()
    for name, experiment in experiments.items():
        rows = experiment["rows"]
        axis.step([row["day"] for row in rows],
                  [row["intake_kcal"] for row in rows], where="post",
                  color=MAIN_COLORS[name], label=MAIN_LABELS[name], linewidth=2.3)
    # DQN과 Double DQN의 리피드 일자를 실제 action 값으로 찾는다.
    for row in experiments["Double DQN"]["rows"]:
        if row["action"] == 3:
            axis.annotate(f'{row["day"]}일 리피드',
                          xy=(row["day"], row["intake_kcal"]),
                          xytext=(-95, -30), textcoords="offset points",
                          arrowprops={"arrowstyle": "->", "color": "#444444"},
                          fontsize=10)
    axis.set(xlabel="경과 일수 (일)", ylabel="하루 섭취 칼로리 (kcal/일)",
             title="90일 식단별 섭취 칼로리 변화 (계단형)",
             xlim=(1, config.SIMULATION_DAYS))
    axis.grid(alpha=0.22)
    axis.legend(loc="upper left")
    return save_figure(figure, "09_daily_intake_step.png")


def adaptation_series(rows):
    """환경 식 BMR = 기본 제지방 BMR - 추가 대사 적응량을 역산한다."""
    return [config.BMR_INTERCEPT + config.BMR_LEAN_COEFFICIENT * row["lean_mass"]
            - row["bmr"] for row in rows]


def plot_metabolic_adaptation(experiments):
    """제지방 감소에 따른 BMR 변화와 별개인 추가 대사 적응량을 비교한다."""
    figure = create_figure(11.5, 5.7)
    axis = figure.subplots()
    for name, experiment in experiments.items():
        rows = experiment["rows"]
        values = adaptation_series(rows)
        axis.plot([row["day"] for row in rows], values,
                  label=f'{MAIN_LABELS[name]} (90일: {values[-1]:.1f})',
                  color=MAIN_COLORS[name], linewidth=2.1)
    axis.set(title="90일간 추가 대사 적응량 변화",
             xlabel="경과 일수 (일)", ylabel="추가 대사 적응량 (kcal/일)",
             xlim=(1, config.SIMULATION_DAYS))
    axis.grid(alpha=0.22)
    axis.legend()
    figure.suptitle("모델 식으로 계산: 370 + 21.6 × 제지방량 - CSV의 BMR",
                    fontsize=10)
    return save_figure(figure, "10_metabolic_adaptation.png")


def plot_daily_energy_deficit(experiments):
    """CSV의 당일 TDEE와 당일 섭취량 차이를 계산해 에너지 수지를 비교한다."""
    figure = create_figure(11.5, 5.6)
    axis = figure.subplots()
    for name, experiment in experiments.items():
        rows = experiment["rows"]
        deficit = [row["tdee"] - row["intake_kcal"] for row in rows]
        axis.step([row["day"] for row in rows], deficit, where="post",
                  color=MAIN_COLORS[name], label=MAIN_LABELS[name], linewidth=2)
    axis.axhline(0, color="#666666", linewidth=1, linestyle="--")
    axis.set(title="90일간 일별 에너지 적자 변화",
             xlabel="경과 일수 (일)", ylabel="일별 에너지 적자 (kcal/일)",
             xlim=(1, config.SIMULATION_DAYS))
    axis.grid(alpha=0.22)
    axis.legend()
    figure.suptitle("TDEE - 하루 섭취량 (양수: 적자, 음수: 잉여)", fontsize=10)
    return save_figure(figure, "11_daily_energy_deficit.png")


def plot_body_composition_breakdown(experiments):
    """90일 총 체중 감소량을 지방과 제지방 감소량으로 나누어 표시한다."""
    figure = create_figure(10.5, 6)
    axis = figure.subplots()
    names = list(experiments)
    fat_losses = [experiments[name]["metrics"]["fat_loss"] for name in names]
    lean_losses = [experiments[name]["metrics"]["lean_loss"] for name in names]
    positions = range(len(names))
    axis.bar(positions, fat_losses, color="#329e86", width=0.58,
             label="지방 감소량")
    axis.bar(positions, lean_losses, bottom=fat_losses, color="#e0a343",
             width=0.58, label="제지방 감소량")
    for index, (fat, lean) in enumerate(zip(fat_losses, lean_losses)):
        total = fat + lean
        axis.text(index, total + 0.16, f"합계 {total:.2f} kg",
                  ha="center", va="bottom", fontsize=10)
        if fat > 0:
            axis.text(index, fat / 2, f"{fat:.2f} kg", ha="center",
                      va="center", fontsize=10, color="white")
        if lean > 0:
            axis.text(index, fat + lean / 2, f"{lean:.2f} kg", ha="center",
                      va="center", fontsize=10)
    axis.set_xticks(list(positions), [MAIN_LABELS[name] for name in names])
    axis.set(title="90일 체중 감소량의 지방·제지방 구성",
             ylabel="감소량 (kg)", ylim=(0, max(f + l for f, l in zip(fat_losses, lean_losses)) * 1.19))
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend()
    figure.suptitle("체성분 변화는 실험 환경의 가정에 따른 시뮬레이션 결과", fontsize=10)
    return save_figure(figure, "12_body_composition_breakdown.png")


def plot_fat_vs_lean_loss(experiments):
    """지방 감소량과 제지방 감소량 사이의 관계를 세 식단에 대해 비교한다."""
    figure = create_figure(10.5, 6.2)
    axis = figure.subplots()
    for name, experiment in experiments.items():
        metrics = experiment["metrics"]
        fat_loss = metrics["fat_loss"]
        lean_loss = metrics["lean_loss"]
        axis.scatter(fat_loss, lean_loss, s=125,
                     color=MAIN_COLORS[name], label=MAIN_LABELS[name], zorder=3)
        # 한눈에 확인할 수 있도록 실제 CSV에서 계산한 두 감소량을 표기한다.
        axis.annotate(f"{MAIN_LABELS[name]}\n({fat_loss:.2f}, {lean_loss:.2f})",
                      xy=(fat_loss, lean_loss), xytext=(10, 9),
                      textcoords="offset points", fontsize=9)
    axis.set(title="지방 감소량과 제지방 감소량의 관계 (90일 최종 평가)",
             xlabel="지방 감소량 (kg)", ylabel="제지방 감소량 (kg)")
    axis.grid(alpha=0.22)
    axis.set_axisbelow(True)
    axis.margins(x=0.24, y=0.28)
    axis.legend(loc="upper left")
    figure.suptitle("오른쪽일수록 지방 감소량이 많고, 아래쪽일수록 제지방 감소량이 적음",
                    fontsize=10)
    return save_figure(figure, "13_fat_vs_lean_loss.png")


def plot_rl_action_timeline(experiments):
    """기본 DQN과 Double DQN이 언제 행동을 바꿨는지 날짜별로 보여 준다."""
    figure = create_figure(12, 3.8)
    axis = figure.subplots()
    names = ["DQN (base)", "Double DQN"]
    rows_by_agent = [experiments[name]["rows"] for name in names]
    action_matrix = [[row["action"] for row in rows] for rows in rows_by_agent]
    action_colors = ["#2f66c0", "#e3a04c", "#b0b0b0", "#9a56ba"]
    cmap = ListedColormap(action_colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    axis.imshow(action_matrix, cmap=cmap, norm=norm, interpolation="nearest",
                aspect="auto", extent=(0.5, config.SIMULATION_DAYS + 0.5, 1.5, -0.5))
    axis.set_yticks([0, 1], [MAIN_LABELS[name] for name in names])
    axis.set_xticks(list(range(1, config.SIMULATION_DAYS + 1, 10)) + [config.SIMULATION_DAYS])
    axis.set(xlabel="경과 일수 (일)", title="DQN과 Double DQN의 날짜별 식단 행동 선택")
    action_names = [ACTION_LABELS[config.ACTION_NAMES[action]]
                    for action in range(config.ACTION_DIM)]
    figure.legend(handles=[Patch(color=color, label=label)
                           for color, label in zip(action_colors, action_names)],
                  loc="outside lower center", ncol=config.ACTION_DIM, fontsize=9)
    return save_figure(figure, "15_rl_action_timeline.png")




def plot_double_dqn_action_and_intake(experiment):
    """Double DQN이 날짜별로 선택한 행동과 실제 섭취량을 함께 보여 준다."""
    rows = experiment["rows"]
    days = [row["day"] for row in rows]
    actions = [row["action"] for row in rows]
    intake = [row["intake_kcal"] for row in rows]

    figure = create_figure(12.5, 7.2)
    axes = figure.subplots(2, 1, sharex=True, height_ratios=[1, 3])
    action_colors = ["#2f66c0", "#e3a04c", "#b0b0b0", "#9a56ba"]
    cmap = ListedColormap(action_colors)
    norm = BoundaryNorm([i - 0.5 for i in range(config.ACTION_DIM + 1)], cmap.N)

    # 행동은 연속적인 수치가 아니므로 날짜별 색 띠로 표시한다.
    axes[0].imshow([actions], cmap=cmap, norm=norm, interpolation="nearest",
                   aspect="auto", extent=(0.5, config.SIMULATION_DAYS + 0.5, -0.5, 0.5))
    axes[0].set(title="날짜별 선택 행동", yticks=[])
    axes[0].tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # 매일 선택한 식단의 칼로리는 계단형 그래프가 변화 시점을 정확하게 보여 준다.
    axes[1].step(days, intake, where="post", color=MAIN_COLORS["Double DQN"],
                 linewidth=2.2, label="하루 섭취 칼로리")
    for row in rows:
        if row["action"] == 3:
            axes[1].scatter(row["day"], row["intake_kcal"], color="#9a56ba",
                            marker="D", zorder=3)
            axes[1].annotate(f'{row["day"]}일 리피드',
                             (row["day"], row["intake_kcal"]),
                             xytext=(-85, -30), textcoords="offset points",
                             arrowprops={"arrowstyle": "->", "color": "#666666"},
                             fontsize=10)
    axes[1].set(xlabel="경과 일수 (일)", ylabel="섭취 칼로리 (kcal/일)",
                title="하루 섭취 칼로리 (계단형)",
                xlim=(0.5, config.SIMULATION_DAYS + 0.5))
    axes[1].set_ylim(min(intake) - 120, max(intake) + 180)
    axes[1].set_xticks(list(range(1, config.SIMULATION_DAYS + 1, 10))
                       + [config.SIMULATION_DAYS])
    axes[1].grid(alpha=0.22)

    action_names = [ACTION_LABELS[config.ACTION_NAMES[action]]
                    for action in range(config.ACTION_DIM)]
    figure.legend(handles=[Patch(color=color, label=label)
                           for color, label in zip(action_colors, action_names)],
                  loc="outside lower center", ncol=config.ACTION_DIM, fontsize=10)
    figure.suptitle("Double DQN 단독 분석: 행동 선택과 섭취 칼로리", fontsize=14)
    return save_figure(figure, "05_double_dqn_action_intake.png")


def plot_double_dqn_body_changes(experiment):
    """Double DQN만의 체중·지방량·제지방량·BMR 변화를 초기값과 비교한다."""
    rows = experiment["rows"]
    days = [0] + [row["day"] for row in rows]
    panels = [
        ("weight", "체중", "체중 (kg)", config.INIT_WEIGHT),
        ("fat_mass", "지방량 (체중 - 제지방량)", "지방량 (kg)",
         config.INIT_WEIGHT - config.INIT_LEAN_MASS),
        ("lean_mass", "제지방량", "제지방량 (kg)", config.INIT_LEAN_MASS),
        ("bmr", "기초대사량", "BMR (kcal/일)", config.INIT_BMR),
    ]
    figure = create_figure(12.5, 8.2)
    axes = figure.subplots(2, 2)
    for axis, (column, title, unit, initial) in zip(axes.flat, panels):
        values = [initial] + metric_series(rows, column)
        axis.plot(days, values, color=MAIN_COLORS["Double DQN"], linewidth=2.1)
        axis.scatter([days[0], days[-1]], [values[0], values[-1]],
                     color=["#64748b", MAIN_COLORS["Double DQN"]], zorder=3)
        axis.set(title=f"{title}: {initial:.2f} → {values[-1]:.2f}",
                 xlabel="경과 일수 (일)", ylabel=unit,
                 xlim=(0, config.SIMULATION_DAYS))
        axis.grid(alpha=0.22)
    figure.suptitle("Double DQN 단독 분석: 90일 신체 지표 변화", fontsize=14)
    return save_figure(figure, "06_double_dqn_body_changes.png")


def plot_double_dqn_energy_and_reward(experiment):
    """Double DQN의 에너지 소비·섭취, 추가 대사 적응, 보상 흐름을 분석한다."""
    rows = experiment["rows"]
    days = [row["day"] for row in rows]
    intake = [row["intake_kcal"] for row in rows]
    tdee = [row["tdee"] for row in rows]
    adaptation = adaptation_series(rows)
    rewards = [row["reward"] for row in rows]
    cumulative = metric_series(rows, "cumulative_reward")

    figure = create_figure(13.5, 8.5)
    axes = figure.subplots(2, 2)

    axes[0, 0].plot(days, tdee, color="#0f766e", label="TDEE (소비)", linewidth=2)
    axes[0, 0].step(days, intake, where="post", color="#d97706",
                    label="섭취 칼로리", linewidth=2)
    axes[0, 0].set(title="에너지 소비량과 섭취량", ylabel="칼로리 (kcal/일)")
    axes[0, 0].legend(fontsize=9)

    axes[0, 1].plot(days, adaptation, color="#7c3aed", linewidth=2)
    axes[0, 1].set(title=f"추가 대사 적응량 (90일: {adaptation[-1]:.1f})",
                   ylabel="추가 대사 적응량 (kcal/일)")

    # 0보다 작은 일별 보상도 지워지지 않게 표시한다.
    axes[1, 0].bar(days, rewards,
                   color=["#059669" if value >= 0 else "#dc2626"
                          for value in rewards], width=0.85)
    axes[1, 0].axhline(0, color="#555555", linewidth=1)
    axes[1, 0].set(title="일별 보상 (음수는 빨간색)", ylabel="일별 보상 (점수)")

    axes[1, 1].plot(days, cumulative, color="#2563eb", linewidth=2)
    axes[1, 1].set(title=f"누적 보상 (90일: {cumulative[-1]:.2f})",
                   ylabel="누적 보상 (점수)")

    for axis in axes.flat:
        axis.set(xlabel="경과 일수 (일)", xlim=(1, config.SIMULATION_DAYS))
        axis.grid(alpha=0.22)
    figure.suptitle("Double DQN 단독 분석: 에너지·대사 적응·보상", fontsize=14)
    return save_figure(figure, "07_double_dqn_energy_reward.png")


def compare_double_dqn():
    """2단계: B가 저장한 Double DQN CSV만을 사용해 상세 분석 그래프를 만든다."""
    experiment = load_csv(MAIN_EXPERIMENTS["Double DQN"])
    return [
        plot_double_dqn_action_and_intake(experiment),
        plot_double_dqn_body_changes(experiment),
        plot_double_dqn_energy_and_reward(experiment),
    ]


def compare_three_diets():
    """3단계: 고정 식단, 대표 DQN, Double DQN을 종합 비교한다."""
    experiments = {
        name: load_csv(filename) for name, filename in MAIN_EXPERIMENTS.items()
    }
    created = [
        plot_three_diet_lines(experiments),
        plot_intake_step_detail(experiments),
        plot_metabolic_adaptation(experiments),
        plot_daily_energy_deficit(experiments),
        plot_body_composition_breakdown(experiments),
        plot_fat_vs_lean_loss(experiments),
        plot_rl_action_counts(experiments),
        plot_rl_action_timeline(experiments),
    ]
    rows = [summary_values(name, experiment, show_actions=(name != "Fixed diet"))
            for name, experiment in experiments.items()]
    created.append(write_summary("16_three_diet_summary.csv", SUMMARY_HEADER, rows))
    return created


def main():
    """저장된 CSV로 DQN 5개 → Double DQN → 3가지 식단 순서의 그래프를 만든다."""
    configure_korean_font()
    try:
        # 필요한 실험 CSV를 확인하되 기존 CSV나 학습 코드는 수정하지 않는다.
        required_files = set(MAIN_EXPERIMENTS.values())
        required_files.update(value[0] for value in DQN_SETTINGS.values())
        for filename in required_files:
            if not (RESULTS_DIR / filename).is_file():
                raise FileNotFoundError(f"Missing {RESULTS_DIR / filename}")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print("[1/3] DQN 하이퍼파라미터 5개 비교")
        dqn_files = compare_dqn_settings()
        print("[2/3] Double DQN 단독 분석")
        double_files = compare_double_dqn()
        print("[3/3] 고정 식단 / 기본 DQN / Double DQN 최종 비교")
        diet_files = compare_three_diets()
    except (OSError, ValueError) as error:
        raise SystemExit(f"그래프 생성 실패: {error}") from error

    print("\n생성된 파일 (docs/analysis):")
    for path in dqn_files + double_files + diet_files:
        print(f"  {path.name}")
    print("\n안내: Epsilon 곡선은 학습 설정으로 계산한 값입니다.")
    print("나머지 그래프는 저장된 90일 평가 CSV를 사용했습니다.")
    print("원본 CSV 및 팀원 A/B의 실험 코드는 수정하지 않았습니다.")
    print("DQN과 Double DQN의 학습 에피소드 수는 서로 다릅니다.")


if __name__ == "__main__":
    main()
