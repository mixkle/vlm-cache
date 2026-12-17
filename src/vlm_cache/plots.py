import matplotlib.pyplot as plt

COLORS = ["#166a96", "#c54b27", "#36794a", "#724998", "#a57b0b", "#526372"]


def save(fig, folder, name, title, note):
    output = folder / "figures"
    output.mkdir(exist_ok=True)
    fig.suptitle(title, x=0.04, y=0.98, ha="left", fontsize=15, fontweight="bold", color="#183349")
    fig.text(0.04, 0.02, "Qwen2.5-VL-3B  /  448 x 448   •   " + note, fontsize=9, color="#435c71")
    fig.tight_layout(rect=(0.015, 0.07, 0.99, 0.91))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=150)
    plt.close(fig)
