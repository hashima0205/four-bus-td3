"""Publication style, panel geometry in millimetres, and figure selections."""
DPI = 600
FONT = "TakaoPGothic"
FONT_SIZE = 8.8
SMALL_FONT = 7.4
AXIS_WIDTH = .60
PDF_CELL_EDGE_WIDTH = .36
TICK_WIDTH = .60
TICK_LENGTH = 2.7
COLORMAP = "viridis"
MISSING_COLOR = "#d8d8d8"
PROBABILITY_LIMITS = (0, 1)
X_TICKS = [300, 350, 400, 450]
Y_TICKS = [0, .1, .2, .3, .4]
X_LABEL = r"同期発電機の機械入力 $P_{\mathrm{m}}$ [MW]"
Y_LABEL = "誘導電動機負荷の基準割合"
P_LABEL = "安全確率"
HAZARDS = ("同期発電機の脱調", "誘導電動機の失速")
SUFFIXES = ("generator", "motor")
METHODS = {
    "fixed_horizon": ("固定ホライゾン", "#0072B2", "-", "o"),
    "scheduled_horizon": ("スケジューリング", "#D55E00", "--", "s"),
    "fine_scheduled_horizon": ("スケジューリング（細分化）", "#009E73", "-.", "^"),
    "randomized_horizon": ("ランダム化", "#8D5190", ":", "D"),
}
MAIN_LONG = (400_000, 800_000, 1_200_000, 1_600_000, 2_000_000)
MAIN_SHORT = (100_000, 200_000, 300_000, 400_000, 500_000)
PROGRESS = {
    "fixed_horizon": MAIN_LONG, "scheduled_horizon": MAIN_LONG,
    "fine_scheduled_horizon": MAIN_SHORT, "randomized_horizon": MAIN_SHORT,
}
CANDIDATES = {
    "fixed_horizon": (1_300_000, 1_500_000, 1_700_000),
    "scheduled_horizon": (1_700_000,),
    "fine_scheduled_horizon": (350_000, 450_000),
    "randomized_horizon": (50_000,),
}
INDIVIDUAL_SIZE = (88, 68)
INDIVIDUAL_AXES = (18.5, 12.0, 48.0, 51.0)
INDIVIDUAL_COLORBAR = (70.0, 12.0, 2.6, 51.0)
PAIR_SIZE = (166, 74)
PAIR_AXES = ((20, 13, 56, 52), (89, 13, 56, 52))
PAIR_COLORBAR = (150, 13, 2.6, 52)
WIDE_SIZE = (178, 77)
A4_SIZE = (166, 161)
