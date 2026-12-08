import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider

from Identification.all_data_identification import IdentificationOrchestrator


def pacejka_force(x: np.ndarray, b: float, c: float, d: float, e: float) -> np.ndarray:
    shaped_slip = b * x
    return d * np.sin(
        c * np.arctan(shaped_slip - e * (shaped_slip - np.arctan(shaped_slip)))
    )


def main():
    parser = argparse.ArgumentParser(description="Interaktivní ruční fitování Pacejkovy formule")
    parser.add_argument(
        "target_dir",
        nargs="?",
        default="",
        help="Podsložka s kalibrovanými CSV logy (stejně jako v all_data_identification.py)",
    )
    parser.add_argument(
        "--start-from",
        type=float,
        default=0.0,
        help="Ořez začátku logu v sekundách (pro Fxr ponech 0.0, aby zůstal rozjezd)",
    )
    parser.add_argument("--use-abs", action="store_true", help="Barvit podle absolutního úhlu řízení")
    parser.add_argument("--image", type=str, default=None, help="Volitelná cesta k PNG obrázku na pozadí")
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=[-1.2, 1.2],
        metavar=("YMIN", "YMAX"),
        help="Rozsah osy Y (pro Figure 3 zadej -2.0 2.0)",
    )
    args = parser.parse_args()

    # Výchozí parametry [B, C, D, E] pro všechny tři křivky
    params = {
        "Přední příčná (Fyf)": [6.13, 1.55, 0.610, 0.48],
        "Zadní příčná (Fyr)": [6.85, 1.85, 0.576, 0.66],
        "Zadní podélná (Fxr)": [2.935, 0.814, 0.8809, -0.138],
    }
    active_curve = "Zadní podélná (Fxr)"
    syncing_sliders = False

    x = np.linspace(-1.0, 1.0, 500)

    fig, axes = plt.subplots(1, 3, figsize=(17, 7.5))
    plt.subplots_adjust(left=0.05, right=0.96, top=0.89, bottom=0.36, wspace=0.24)
    fig.suptitle("Interaktivní ladění Pacejkovy formule", fontsize=14)

    # 1. Vykreslení pozadí (buď PNG obrázek, nebo reálná data z logů)
    if args.image:
        bg_img = plt.imread(args.image)
        for ax in axes:
            ax.imshow(
                bg_img,
                extent=[-1.0, 1.0, args.ylim[0], args.ylim[1]],
                aspect="auto",
                zorder=0,
            )
    elif args.target_dir:
        orchestrator = IdentificationOrchestrator(Path(args.target_dir))
        orchestrator.load_and_process_logs(start_from=args.start_from)
        if orchestrator.all_st_data:
            cmap, min_angle, max_angle, get_color = orchestrator._get_color_map_info(use_abs=args.use_abs)
            for data in orchestrator.all_st_data:
                c = get_color(data["cmd_angle"])
                axes[0].scatter(data["alpha_f"], data["Fyf_koeff"], s=3, alpha=0.3, color=c, zorder=1)
                axes[1].scatter(data["alpha_r"], data["Fyr_koeff"], s=3, alpha=0.3, color=c, zorder=1)
                axes[2].scatter(data["lamda_r"], data["Fxr_koeff"], s=3, alpha=0.3, color=c, zorder=1)

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min_angle, vmax=max_angle))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=axes, shrink=0.85, pad=0.015)
            cbar.set_label("Absolutní povel řízení [°]" if args.use_abs else "Povel řízení [°]")

    # 2. Vykreslení interaktivních Pacejkových křivek
    lines = {}
    ax_map = {
        "Přední příčná (Fyf)": axes[0],
        "Zadní příčná (Fyr)": axes[1],
        "Zadní podélná (Fxr)": axes[2],
    }
    configs = [
        ("Přední příčná (Fyf)", "Přední náprava: Fyf vs αf", "Skluzový úhel αf [rad]", "Laterální síla Fyf koeff [-]"),
        ("Zadní příčná (Fyr)", "Zadní příčná: Fyr vs αr", "Skluzový úhel αr [rad]", "Laterální síla Fyr koeff [-]"),
        ("Zadní podélná (Fxr)", "Zadní podélná: Fxr vs λ_r", "Podélný skluz λ_r [-]", "Podélná síla Fxr koeff [-]"),
    ]

    for name, title, xlabel, ylabel in configs:
        ax = ax_map[name]
        p = params[name]
        is_active = name == active_curve
        (line,) = ax.plot(
            x,
            pacejka_force(x, *p),
            linewidth=2.5 if is_active else 1.8,
            color="red" if is_active else "royalblue",
            zorder=5,
            label=f"B={p[0]:.2f}, C={p[1]:.2f}, D={p[2]:.3f}, E={p[3]:.2f}",
        )
        lines[name] = line
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(args.ylim[0], args.ylim[1])
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper left", fontsize=8.5)

    # 3. Ovládací prvky: výběr křivky, tlačítko pro výpis a 4 slidery
    ax_radio = plt.axes([0.05, 0.13, 0.19, 0.14])
    radio = RadioButtons(ax_radio, tuple(params.keys()), active=2)

    ax_btn = plt.axes([0.05, 0.05, 0.19, 0.05])
    btn_print = Button(ax_btn, "Vypiš koeficienty")

    init_p = params[active_curve]
    ax_b = plt.axes([0.35, 0.23, 0.58, 0.03])
    ax_c = plt.axes([0.35, 0.18, 0.58, 0.03])
    ax_d = plt.axes([0.35, 0.13, 0.58, 0.03])
    ax_e = plt.axes([0.35, 0.08, 0.58, 0.03])

    s_b = Slider(ax_b, "B (Stiffness)", 0.5, 25.0, valinit=init_p[0], valfmt="%1.2f")
    s_c = Slider(ax_c, "C (Shape)", 0.5, 2.5, valinit=init_p[1], valfmt="%1.2f")
    s_d = Slider(ax_d, "D (Peak / μ)", 0.1, 1.5, valinit=init_p[2], valfmt="%1.3f")
    s_e = Slider(ax_e, "E (Curvature)", -3.0, 1.0, valinit=init_p[3], valfmt="%1.2f")

    def update_curve(_val):
        if syncing_sliders:
            return
        p = [s_b.val, s_c.val, s_d.val, s_e.val]
        params[active_curve] = p
        line = lines[active_curve]
        line.set_ydata(pacejka_force(x, *p))
        line.set_label(f"B={p[0]:.2f}, C={p[1]:.2f}, D={p[2]:.3f}, E={p[3]:.2f}")
        ax_map[active_curve].legend(loc="upper left", fontsize=8.5)
        fig.canvas.draw_idle()

    def on_curve_change(label):
        nonlocal active_curve, syncing_sliders
        active_curve = label
        for name, line in lines.items():
            is_act = name == label
            line.set_color("red" if is_act else "royalblue")
            line.set_linewidth(2.5 if is_act else 1.8)

        syncing_sliders = True
        p = params[active_curve]
        s_b.set_val(p[0])
        s_c.set_val(p[1])
        s_d.set_val(p[2])
        s_e.set_val(p[3])
        syncing_sliders = False
        fig.canvas.draw_idle()

    def on_print_clicked(_event):
        pf = params["Přední příčná (Fyf)"]
        pr = params["Zadní příčná (Fyr)"]
        px = params["Zadní podélná (Fxr)"]
        print("\n--- Aktuální parametry Pacejky [B, C, D, E] ---")
        print(f"front_lateral_pacejka     = [{pf[0]:.3f}, {pf[1]:.3f}, {pf[2]:.4f}, {pf[3]:.3f}]")
        print(f"rear_lateral_pacejka      = [{pr[0]:.3f}, {pr[1]:.3f}, {pr[2]:.4f}, {pr[3]:.3f}]")
        print(f"rear_longitudinal_pacejka = [{px[0]:.3f}, {px[1]:.3f}, {px[2]:.4f}, {px[3]:.3f}]")

    s_b.on_changed(update_curve)
    s_c.on_changed(update_curve)
    s_d.on_changed(update_curve)
    s_e.on_changed(update_curve)
    radio.on_clicked(on_curve_change)
    btn_print.on_clicked(on_print_clicked)

    plt.show()


if __name__ == "__main__":
    main()