from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import fit_lib as fit
import BM29_lib as BM29
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams["text.usetex"] = False
from scipy import optimize
from scipy.optimize import curve_fit

POPG = [
    # "BVI_S11", #: "15 mM POPG + 6 μM aSynWT",
    # "BVI_S12", #: "15 mM POPG + 9 μM aSynWT",
    "BVI_S14", #: "15 mM POPG + 25 μM aSynWT",
    "BVI_S15", #: "15 mM POPG + 50 μM aSynWT",
    "BVI_S16", #: "15 mM POPG + 75 μM aSynWT",
    "BVI_S17", #: "15 mM POPG + 100 μM aSynWT",
]

who = POPG

if __name__ == "__main__":
    # =============================================================================
    DAY = "Dec15"
    task_name = "POPG_bimodal"

    this_file = Path(__file__).resolve()
    analysis_BM29_July2026 = this_file.parent.parent
    target_folder = analysis_BM29_July2026 / "Results_and_Figures" / DAY / task_name
    if not target_folder.exists():
        target_folder.mkdir()

    fit_function = lambda q, R1, s1, R2, s2, w,  rho_h1,   rho_h2,   sigma_h1,  sigma_h2,  sigma_c,    z_h,   scale, c4: fit.ULV_spheric_asym_lognormal_bimodal(q, R1, s1, R2, s2, w, rho_h1,   rho_h2,   sigma_h1,  sigma_h2,  sigma_c,    z_h,   scale,      0, 0, c4)
    fit_function_name = "ULV_spheric_asym_C4_lognormal_bimodal"

    for sample in who:
        count = 0
        while (count < 4):
            block = sample.split("_")[0]
            block_path = BM29.blockpath(block)
            dir_names = [x.name for x in block_path.iterdir()]
            for dir_name in dir_names:
                if dir_name[:-13].endswith(sample):
                    sub_dat_path = block_path / dir_name / "avg_and_sub" / BM29.sample_dict[sample]
                    q, I, I_err_Poisson = np.loadtxt(sub_dat_path, unpack=True)

            mask = (q >= 0.07) & (q <= 5.1)
            q    = q[mask]
            I    = I[mask]
            I_err_Poisson = I_err_Poisson[mask]

            Ierr = BM29.Poisson_error_focus_minimum_highq(q, I_err_Poisson)

            thinning = 2
            q_thinned = q[::thinning]
            I_thinned = I[::thinning]
            I_err_thinned = Ierr[::thinning]
            
            # ========================== Setting Bounds ==============================
            # POPG pure: ULV_spheric_asym_C4_lognormal
            # [10.79, 0.7079, 1.104, 2.5, 0.4985, 0.1854, 0.7654, 1.821, 3.566e-07, 0.0003044],

            # p0           = [    R1,   s1,   R2,   s2,   w,  rho_h1, rho_h2, sigma_h1, sigma_h2, sigma_c,   z_h,  scale,    c4]
            lower_bounds   = [   9.5, 0.05,   11, 0.05,   0,    0.80,   0.80,     0.13,     0.13,     0.5,   1.5,   0.00,  0.00]
            upper_bounds   = [  15.5, 1.00,   30, 1.00,   1,    2.50,   2.50,     0.60,     0.60,     1.2,   2.0,   1.00,  1.00]

            if count == 0:
                R1 = 10.79
                s1 = 0.7079
                R2 = R1 * np.sqrt(2)
                s2 = s1
                w = 0.5
                p0 = [R1,   s1,   R2,   s2,   w, 1.104, 1.8, 0.4985, 0.1854, 0.7654, 1.821, 3.566e-07, 0.0003044]
            elif count == 1:
                R1 = 10.79
                s1 = 0.7079
                R2 = R1 * np.sqrt(3)
                s2 = s1
                w = 0.5
                p0 = [R1,   s1,   R2,   s2,   w, 1.104, 1.8, 0.4985, 0.1854, 0.7654, 1.821, 3.566e-07, 0.0003044]
            elif count == 2:
                R1 = 10.79
                s1 = 0.7079
                R2 = R1 * 2
                s2 = s1
                w = 0.5
                p0 = [R1,   s1,   R2,   s2,   w, 1.104, 1.8, 0.4985, 0.1854, 0.7654, 1.821, 3.566e-07, 0.0003044]
            elif count == 3:
                R1 = 10.79 * np.sqrt(2)
                s1 = 0.7079
                R2 = 10.79 * np.sqrt(4)
                s2 = s1
                w = 0.5
                p0 = [R1,   s1,   R2,   s2,   w, 1.104, 1.8, 0.4985, 0.1854, 0.7654, 1.821, 3.566e-07, 0.0003044]

            print(f"Now fitting (count={count}) with {fit_function_name} sample {sample} ...")            
            #======================== Fit ===========================================
            try:
                popt, pcov = curve_fit(
                    fit_function,
                    q_thinned,
                    I_thinned,
                    sigma=I_err_thinned,
                    maxfev=5000,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds)
                )
            except RuntimeError:
                print("Maximum number of evaluations reached — skipping this fit.")
                continue

            param_names = ["R1_fit", "s1_fit", "R2_fit", "s2_fit", "w_fit",  "rho_h1_fit",   "rho_h2_fit",   
                           "sigma_h1_fit",  "sigma_h2_fit",  "sigma_c_fit",    "z_h_fit",   "scale_fit", "c4_fit"]
            
            perr = np.sqrt(np.diag(pcov))
            fit_lib_entry = "["
            for name, value in zip(param_names, popt):
                globals()[name] = value
                fit_lib_entry += f"{value:.4g}, "
            fit_lib_entry = fit_lib_entry[:-2]
            fit_lib_entry += "]"
            print(fit_lib_entry)
            chi2, info_text_print = fit.all_info(q, I, Ierr, param_names, p0, popt, perr, fit_function, lower_bounds, upper_bounds)

            this_file = Path(__file__).resolve()
            analysis_BM29_July2026 = this_file.parent.parent
            target_folder = analysis_BM29_July2026 / "Results_and_Figures" / DAY / task_name / sample
            if not target_folder.exists():
                target_folder.mkdir()

            print("Fit successful with chi2 = ", chi2)
            # print(info_text_print)
            with open(target_folder/f"{sample}_{DAY}.txt", "a", encoding="utf-8") as k:
                k.write(f"\n\n{BM29.sample_dict[sample]} fitted (count={count}) using {fit_function_name} with chi2 = {chi2}\n" + fit_lib_entry + "\n###########################################\n")

            # chi2_reference = BM29.get_chi2(sample, "Poisson_error_focus_minimum_highq")
            # if chi2 < chi2_reference + 30:
            #=========================== Plot ===========================================
            q_fit = np.linspace(min(q), max(q), 1000)
            plt.close("all")
            plt.figure(figsize=(12, 7.5))
            plt.errorbar(q, I, Ierr, marker="o", markersize=3,markeredgewidth=1,ecolor="Blue",      markeredgecolor='Blue',      markerfacecolor='None', alpha=0.5, ls="None", label='I_SUB', zorder=1)
            plt.loglog(q_fit, fit_function(q_fit, *popt), color='red', label='Fit')
            plt.loglog(q_fit, fit_function(q_fit, *p0), color='orange', label='initial guess')
            plt.loglog(q_fit, fit.powerlaw_bgr(q_fit, 0, 0, c4_fit), color='black', label='pow law bgr')
            plt.loglog(q_fit, fit.powerlaw_bgr(q_fit, 0, 0, p0[-1]), color='black', label='initial bgr', ls="--")

            plt.xlabel('$q [1/\\mathrm{nm}]$')
            plt.ylabel('$I(q) [\\mathrm{cm}^{-1}]$')
            plt.title(f'{BM29.sample_dict[sample]} \nusing {fit_function_name}')
            plt.grid(True)
            legend = plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), alignment='left')
            legend.set_title(info_text_print)
            plt.tight_layout()
            plt.savefig(target_folder / f"{sample}__{count}_{DAY}.png",dpi=100, bbox_inches='tight', pad_inches=0.05)

            g = BM29.plot_together_lognorm_polydisp([sample], fit_function_name="ULV_spheric_asym_C4_lognormal_bimodal", colortype=None, multimodality="bimodal", params=popt)
            g.savefig(target_folder / f"{sample}__{count}_{DAY}_polydisp.png", dpi=100, bbox_inches='tight')

            count += 1
