# -*- coding: utf-8 -*-
"""Manuscript v6 (method paper): coverage-aware fingerprint update (CAFU).
Inline math in $...$ (omml.py syntax); citations [@key]; tables, figures and algorithm as blocks.
Numbers come from results/v6/summary_v6.json, results/v6/kappa.json and the v5 summary (drift)."""

TITLE = ("Coverage-Aware Fingerprint Database Update for Cellular Location-Based Services After Network Changes")
AUTHOR = "AYMAN ELNASHAR, (Senior Member, IEEE)"
AFFIL = "Khalifa University, Abu Dhabi, United Arab Emirates"
CORR = "Corresponding author: Ayman Elnashar (e-mail: ayman.elnashar@ku.ac.ae)."

ABSTRACT = (
    "Cellular location-based services (LBS) and emergency calls need network-side positioning where satellite "
    "positioning is unavailable, such as indoors and in street canyons. Cellular fingerprinting serves this need, but its radio map goes out of date "
    "whenever a site is added or an antenna is re-steered, and is usually repaired by a drive test. We propose a "
    "coverage-aware fingerprint update policy (CAFU) that chooses the update for each changed cell rather than "
    "one technique everywhere. A reconfigured cell receives the commanded change in antenna gain and power; a new "
    "cell receives a calibrated propagation-model prediction, corrected by learning from unlabeled user reports "
    "only when a label-free coverage statistic shows that the reports cover at least half of its service area; "
    "and uncovered areas become requests for short labeled drives. Thresholds were set on development cities "
    "with mixed indoor and outdoor users. In simulation, CAFU is significantly more accurate than every fixed "
    "label-free policy after a new site, for outdoor and mixed users and on 12 fresh confirmation cities, and "
    "after a reconfiguration it matches a re-survey within 1 m. On a public Vienna drive-test dataset with a "
    "hidden site, later drives cover a median of 4% of a new cell's service area, so CAFU does not learn; it "
    "restores availability at all 17 sites and lowers the median error by 16.6 m at site level ($p = 0.045$), but "
    "not significantly at region level.")

INDEX_TERMS = ("Cellular positioning, fingerprinting, location-based services, minimization of drive tests, "
               "propagation modeling, radio map, received signal strength, seamless positioning.")

REFS = {
    "elnbook14": "A. Elnashar, M. A. El-Saidny, and M. R. Sherif, \u2039Design, Deployment and Performance of 4G-LTE Networks: A Practical Approach\u203a. Chichester, U.K.: Wiley, 2014, doi: 10.1002/9781118703434.",
    "elnbook18": "A. Elnashar and M. A. El-Saidny, \u2039Practical Guide to LTE-A, VoLTE and IoT: Paving the Way Towards 5G\u203a. Chichester, U.K.: Wiley, 2018, doi: 10.1002/9781119063407.",
    "elnlte13": "A. Elnashar and M. A. El-Saidny, \u201cLooking at LTE in practice: A performance analysis of the LTE system based on field test results,\u201d IEEE Veh. Technol. Mag., vol. 8, no. 3, pp. 81\u201392, Sep. 2013, doi: 10.1109/MVT.2013.2268334.",
    "elnainative": "A. Elnashar, M. Bin Shakar, H. Otrok, A. Mourad, S. Naser, and S. Muhaidat, \u201cAI-native 6G networks: A comprehensive survey on architecture, enabling technologies, functional capabilities, and the path to autonomous connectivity,\u201d IEEE Open J. Commun. Soc., vol. 7, pp. 14092\u201314119, 2026, doi: 10.1109/OJCOMS.2026.3742848.",
    "elncmwave": "A. Elnashar, S. Naser, E. Bahingayi, B. Alyas, S. Muhaidat, and M. Uysal, \u201cBridging mid-band and upper mid-band: A comprehensive coverage and capacity evaluation of 6G at 7 GHz cmWave versus 5G NR at 3.5 GHz,\u201d IEEE Open J. Commun. Soc., vol. 7, pp. 10404\u201310426, 2026, doi: 10.1109/OJCOMS.2026.3725774.",
    "elnisac": "A. Elnashar, M. Bin Shakar, and S. Muhaidat, \u201cIntegrated sensing and communication in 6G: A comprehensive survey of use cases, enabling technologies, standardization roadmap, and monetization frameworks,\u201d IEEE Open J. Commun. Soc., vol. 7, pp. 7898\u20137920, 2026, doi: 10.1109/OJCOMS.2026.3712109.",
    "bahl": "P. Bahl and V. N. Padmanabhan, “RADAR: An in-building RF-based user location and tracking system,” in Proc. IEEE INFOCOM, Tel Aviv, Israel, Mar. 2000, vol. 2, pp. 775–784.",
    "ts38305": "3GPP, “NG Radio Access Network (NG-RAN); Stage 2 functional specification of user equipment (UE) positioning in NG-RAN,” TS 38.305.",
    "ts36305": "3GPP, “Evolved Universal Terrestrial Radio Access Network (E-UTRAN); Stage 2 functional specification of user equipment (UE) positioning in E-UTRAN,” TS 36.305.",
    "mondal": "R. U. Mondal, T. Ristaniemi, and J. Turkka, “Cluster-based RF fingerprint positioning using LTE and WLAN signal strengths,” Int. J. Wireless Inf. Netw., vol. 24, no. 4, pp. 413–423, 2017, doi: 10.1007/s10776-017-0369-9.",
    "pan": "G. Pan et al., “AI-driven wireless positioning: Fundamentals, standards, state-of-the-art, and challenges,” arXiv:2501.14970, 2025.",
    "zhangfield": "H. Zhang, Z. Zhang, S. Zhang, S. Xu, and S. Cao, “Fingerprint-based localization using commercial LTE signals: A field-trial study,” arXiv:1907.00594, 2019.",
    "lilei": "D. Li and Y. Lei, “Deep learning for fingerprint-based outdoor positioning via LTE networks,” Sensors, vol. 19, no. 23, Art. no. 5180, 2019, doi: 10.3390/s19235180.",
    "ts37320": "3GPP, “Radio measurement collection for minimization of drive tests (MDT); Overall description; Stage 2,” TS 37.320.",
    "hapsari": "W. A. Hapsari, A. Umesh, M. Iwamura, M. Tomala, B. Gyula, and B. Sébire, “Minimization of drive tests solution in 3GPP,” IEEE Commun. Mag., vol. 50, no. 6, pp. 28–36, Jun. 2012.",
    "viel": "A. Viel et al., “Dealing with network changes in cellular fingerprint positioning systems,” in Proc. Int. Conf. Localization GNSS (ICL-GNSS), 2017, pp. 1–6.",
    "zhang": "Y. Zhang et al., “Transfer learning-based outdoor position recovery with cellular data,” IEEE Trans. Mobile Comput., vol. 20, no. 5, pp. 2094–2110, May 2021, doi: 10.1109/TMC.2020.2968899.",
    "chahoud": "T. Chahoud, L. M. Amorosa, R. Marini, and L. De Nardis, “Improving outdoor multi-cell fingerprinting-based positioning via mobile data augmentation,” IEEE Trans. Mobile Comput., 2026, doi: 10.1109/TMC.2026.3752915 (arXiv:2509.19405).",
    "jung": "S.-H. Jung and D. Han, “Automated construction and maintenance of Wi-Fi radio maps for crowdsourcing-based indoor positioning systems,” IEEE Access, vol. 6, pp. 1764–1777, 2018.",
    "huang": "B. Huang, Z. Xu, B. Jia, and G. Mao, “An online radio map update scheme for WiFi fingerprint-based localization,” IEEE Internet Things J., vol. 6, no. 4, pp. 6909–6918, Aug. 2019, doi: 10.1109/JIOT.2019.2912808.",
    "niu": "X. Niu, Z. Zhang, A. Wang, J. Liu, and S. Liu, “Online learning-based WiFi radio map updating considering high-dynamic environmental factors,” IEEE Access, vol. 7, pp. 110074–110085, 2019, doi: 10.1109/ACCESS.2019.2933583.",
    "chiu": "K. H. Chiu, H. Yin, W. Zhuo, C.-H. Lee, and S.-H. G. Chan, “Graph-based fingerprint update using unlabelled WiFi signals,” Proc. ACM Interact. Mob. Wearable Ubiquitous Technol., 2025, doi: 10.1145/3712277.",
    "tr38843": "3GPP, “Study on artificial intelligence (AI)/machine learning (ML) for NR air interface,” TR 38.843, v18.0.0, Dec. 2023.",
    "romero": "D. Romero and S.-J. Kim, “Radio map estimation: A data-driven approach to spectrum cartography,” IEEE Signal Process. Mag., vol. 39, no. 6, pp. 53–72, Nov. 2022, doi: 10.1109/MSP.2022.3200175.",
    "levie": "R. Levie, Ç. Yapar, G. Kutyniok, and G. Caire, “RadioUNet: Fast radio map estimation with convolutional neural networks,” IEEE Trans. Wireless Commun., vol. 20, no. 6, pp. 4001–4015, Jun. 2021.",
    "sionna": "J. Hoydis et al., “Sionna RT: Differentiable ray tracing for radio propagation modeling,” arXiv:2303.11103, 2023.",
    "hoydis": "J. Hoydis et al., “Learning radio environments by differentiable ray tracing,” arXiv:2311.18558, 2023.",
    "khan": "L. U. Khan, Z. Han, W. Saad, E. Hossain, M. Guizani, and C. S. Hong, “Digital twin of wireless systems: Overview, taxonomy, challenges, and opportunities,” IEEE Commun. Surveys Tuts., vol. 24, no. 4, pp. 2230–2254, 2022, doi: 10.1109/COMST.2022.3198273.",
    "studer": "C. Studer, S. Medjkouh, E. Gönültaş, T. Goldstein, and O. Tirkkonen, “Channel charting: Locating users within the radio environment using channel state information,” IEEE Access, vol. 6, pp. 47682–47698, 2018.",
    "polyzos": "K. D. Polyzos et al., “Bayesian active learning for sample efficient 5G radio map reconstruction,” IEEE Trans. Wireless Commun., vol. 23, no. 12, 2024.",
    "qureshi": "H. N. Qureshi and A. Imran, “Optimal bin width for autonomous coverage estimation using MDT reports in the presence of user positioning error,” IEEE Commun. Lett., vol. 23, no. 4, pp. 716–719, Apr. 2019.",
    "vienna": "M. Wiedner et al., “The Vienna 4G/5G drive-test dataset,” arXiv:2603.02638, 2026; data: Zenodo, v1.0.5, doi: 10.5281/zenodo.18322065.",
    "donext": "H. Schippers, M. Geis, S. Böcker, and C. Wietfeld, “DoNext: An open-access measurement dataset for machine learning-driven 5G mobile network analysis,” IEEE Trans. Mach. Learn. Commun. Netw., vol. 3, pp. 585–604, 2025, doi: 10.1109/TMLCN.2025.3564239.",
    "berlin": "R. Hernangómez et al., “Berlin V2X: A machine learning dataset from multiple vehicles and radio access technologies,” in Proc. IEEE 97th Veh. Technol. Conf. (VTC2023-Spring), 2023.",
    "anagnostopoulos": "G. G. Anagnostopoulos and A. Kalousis, “A reproducible comparison of RSSI fingerprinting localization methods using LoRaWAN,” arXiv:1908.05085, 2019.",
    "tr38901": "3GPP, “Study on channel model for frequencies from 0.5 to 100 GHz,” TR 38.901.",
    "cost231": "E. Damosso, Ed., \u2039Digital Mobile Radio Towards Future Generation Systems: COST 231 Final Report\u203a. Brussels, Belgium: European Commission, 1999.",
    "rasmussen": "C. E. Rasmussen and C. K. I. Williams, \u2039Gaussian Processes for Machine Learning\u203a. Cambridge, MA, USA: MIT Press, 2006.",
    "unet": "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in Proc. Med. Image Comput. Comput.-Assist. Intervent. (MICCAI), LNCS 9351, 2015, pp. 234–241.",
    "newson": "P. Newson and J. Krumm, “Hidden Markov map matching through noise and sparseness,” in Proc. 17th ACM SIGSPATIAL Int. Conf. Adv. Geogr. Inf. Syst., 2009, pp. 336–343.",
    "bkm": "City of Vienna, “Baukörpermodell (building body model),” Open Government Data Austria, data.gv.at, CC BY 4.0.",
    "wilcoxon": "F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bull., vol. 1, no. 6, pp. 80–83, 1945.",
    "good": "P. Good, \u2039Permutation, Parametric and Bootstrap Tests of Hypotheses\u203a, 3rd ed. New York, NY, USA: Springer, 2005.",
    "schuirmann": "D. J. Schuirmann, “A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability,” J. Pharmacokinet. Biopharm., vol. 15, no. 6, pp. 657–680, 1987.",
    "clopper": "C. J. Clopper and E. S. Pearson, “The use of confidence or fiducial limits illustrated in the case of the binomial,” Biometrika, vol. 26, no. 4, pp. 404–413, 1934.",
}

B = []
def H1(t): B.append(("h1", t))
def H2(t): B.append(("h2", t))
def Pp(t): B.append(("p", t))
def EQ(t, label): B.append(("eq", t, label))
def BUL(items): B.append(("bul", items))
def FIG(f, cap): B.append(("fig", f, cap))
def TAB(cap, head, rows, widths, notes=None, key=None): B.append(("tab", cap, head, rows, widths, notes, key))
def ALG(title, lines): B.append(("alg", title, lines))

# =============================================================== I
H1("Introduction")
Pp("Cellular operators must locate users for location-based services (LBS) and emergency calls where global navigation satellite systems (GNSS) are unavailable to "
   "the network: indoors, in street canyons, and whenever a handset does not report its satellite fix."
   " Radio-based network positioning covers these cases and lets service continue without a break between "
   "outdoor and indoor environments, as specified by the 3rd Generation Partnership Project (3GPP), the body that "
   "writes cellular standards [@ts38305], [@ts36305]. Fingerprint positioning is one such method. A radio "
   "map stores, for each point of a grid, the reference signal received power (RSRP) of every cell heard there. "
   "RSRP is the power of a cell's reference signal at the handset, in dBm (decibels relative to 1 mW), and a user's measurement report is located by "
   "finding the stored entries it most resembles [@bahl], [@mondal]. The method needs no timing hardware and "
   "works for every handset, indoors or outdoors, because it uses reports that handsets already send. Outdoor "
   "field trials on Long Term Evolution (LTE, the 4G radio standard) networks report errors from about 20 m to a few hundred meters depending on density and data "
   "[@zhangfield], [@lilei], [@pan].")
Pp("The database is valid only for the network on which it was recorded. Operators add sites, change antenna tilt "
   "(the vertical pointing angle of the beam) and azimuth (its horizontal direction), and adjust transmit power "
   "as part of routine network design and optimization [@elnbook14], [@elnbook18]. "
   "After such a change, stored values no longer match what users measure, and a new cell is missing from the "
   "database. The usual repair is a drive test, in which a vehicle with a scanner and a satellite receiver "
   "measures the area again, as in operator field campaigns [@elnlte13]. Drive tests cost time and money, so 3GPP introduced minimization of drive "
   "tests (MDT), a function that collects measurement reports from ordinary handsets, called user equipment (UE) "
   "[@ts37320], [@hapsari]. MDT reports often lack a trusted position; we call such reports unlabeled, and a report "
   "with a trusted position labeled.")
Pp("Work on fingerprint updating usually applies one technique to every change: a propagation model, learning "
   "from unlabeled reports, or crowdsourced relabeling [@viel], [@chahoud], [@huang], [@chiu]. In a preliminary "
   "benchmark we found that no single technique is best for all change types. After a reconfiguration of existing "
   "cells, adding the commanded change in antenna gain to the stored values is as good as a new survey. A "
   "propagation model, which predicts RSRP from geometry and the antenna settings, is worse there because it "
   "discards the measured shadowing (the location-dependent loss caused by buildings and terrain). After a new site, the new cells have "
   "no stored values, so a model is needed. Learning from unlabeled reports helps only when those reports cover "
   "the new cell's service area, which on real data they rarely do.")
Pp("This paper treats fingerprint maintenance as a decision made for each changed cell rather than "
   "as a single estimator. To our knowledge, no previous fingerprint-update method (i) selects the update operator per changed "
   "cell from the change type in the configuration record, (ii) decides from unlabeled data alone, through an "
   "explicit coverage statistic, whether learning from those data can be trusted, or (iii) turns the cells that "
   "fail this test into a ranked request for labeled measurements. The contributions are the following.")
BUL([
    "1) A coverage-aware fingerprint update policy (CAFU) with three rules: the configuration delta (the "
    "commanded change in antenna gain and power) for reconfigured cells, a calibrated propagation model for new cells, and residual learning from unlabeled "
    "reports only when an MDT coverage statistic exceeds a threshold. Cells that fail the test generate drive "
    "requests ranked by coverage gaps and historical traffic, and every candidate database is checked by a "
    "label-free verification gate before it is installed.",
    "2) A formulation of fingerprint updating as a choice of update operator per cell under a "
    "labeled-measurement budget, and the MDT coverage statistic $\\kappa_c$, which is computed from unlabeled "
    "reports alone and predicts whether residual learning can be trusted.",
    "3) An evaluation on simulated test cities with known "
    "ground truth and outdoor and indoor users, and on the public Vienna 4G/5G drive-test dataset [@vienna] with "
    "chronological splits. Thresholds are set on development cities only, and the main result is confirmed on 12 "
    "fresh cities. CAFU is compared with every fixed policy, a cell identity (cell-ID) baseline, a "
    "neural-network matcher, ablations of the learning step and re-survey upper bounds.",
    "4) Evidence on what does and does not work. In simulation CAFU is significantly more accurate than every "
    "fixed label-free policy after a new site, for outdoor and mixed users and on the confirmation cities, and "
    "ties the best after a reconfiguration; it restores availability at every real site. Coverage-gap drive "
    "planning is reported as a negative result, and the coverage statistic explains why learning is never "
    "triggered on the real drives.",
])
Pp("Section II reviews related work. Section III states the system model and the problem. Section IV presents "
   "CAFU. Section V describes the evaluation, Section VI the results and Section VII the discussion and limitations. Section VIII "
   "concludes.")

# =============================================================== II
H1("Related Work")
H2("Cellular Fingerprint Positioning")
Pp("Weighted k-nearest-neighbor (kNN) matching, which places a user at a weighted average of the $K$ "
   "stored points whose signal values are closest to the measurement, was introduced for indoor wireless local "
   "area network (WLAN) positioning [@bahl] and has been applied to LTE outdoors with MDT data [@mondal], with deep networks "
   "[@zhangfield], [@lilei] and with data augmentation of operator MDT records [@chahoud]. A recent survey treats "
   "database construction, updating and matching as separate stages [@pan], and 3GPP has studied artificial intelligence (AI) and machine "
   "learning positioning with labeled data from positioning reference units (devices at known places) "
   "[@tr38843]. Outdoor fingerprinting with sparse data can have errors of hundreds of meters; a reproducible "
   "study on LoRaWAN, a low-power wide-area network, reports a median of 204 m for its best method [@anagnostopoulos].")
H2("Updating Fingerprint Databases")
Pp("Most update methods come from indoor Wi-Fi. Jung and Han build and maintain radio maps from crowdsourced "
   "fingerprints without locations [@jung]. Huang et al. refine a Gaussian-process (GP) radio map online from "
   "crowdsourced measurements with noisy location labels [@huang]. Niu et al. update maps online while accounting "
   "for crowd effects [@niu]. Chiu et al. update fingerprints from unlabeled signals after access points move, "
   "change power or appear, using a graph neural network, a network that learns over the links between measurements [@chiu]. For cellular networks, Viel et al. study the "
   "detection and tracking of configuration changes in crowdsourced fingerprint systems [@viel], and Zhang et al. "
   "transfer positioning models across domains with telecom data [@zhang]. Table {tab:related} compares these works. None "
   "of them selects the update method per change type, tests whether unlabeled data cover the changed area, or "
   "plans labeled measurements where they do not.")
TAB("Comparison with related fingerprint-update work.",
    ["Work", "Signal", "Update data", "Per-change rule", "Plans drives"],
    [["[@jung]", "Wi-Fi", "Unlabeled crowd", "No", "No"],
     ["[@huang]", "Wi-Fi", "Crowd, noisy labels", "No", "No"],
     ["[@niu]", "Wi-Fi", "Online, phone sensors", "No", "No"],
     ["[@chiu]", "Wi-Fi", "Unlabeled signals", "No", "No"],
     ["[@viel]", "Cellular", "Crowdsourced", "Detects changes", "No"],
     ["[@chahoud]", "Cellular", "MDT augmentation", "No", "No"],
     ["[@polyzos]", "5G map", "Selected labels", "No", "Yes (active)"],
     ["This work", "Cellular", "CM, model, MDT, drives", "Yes", "Yes (coverage gaps)"]],
    [800, 760, 1360, 1060, 1060], key="related")
H2("Radio Maps, Propagation Models and Twins")
Pp("Radio map estimation interpolates signal strength from spatial measurements [@romero]; RadioUNet predicts "
   "maps from building layouts with a U-Net, a convolutional encoder and decoder with skip connections [@levie], "
   "[@unet]. Ray tracing computes propagation paths geometrically from a 3D model of the environment. It is now "
   "differentiable [@sionna], so it can be calibrated against measurements [@hoydis], and it is the core of many "
   "proposals for a network digital twin, a software replica of the network that is kept up to date [@khan]; AI-native 6G architectures expect such models to be "
   "maintained by the network itself [@elnainative]. Measurement-calibrated propagation models are also used to "
   "compare coverage across 5G and 6G bands [@elncmwave]. Channel charting learns a map of relative user positions from channel measurements without "
   "labels [@studer]. Our propagation model is far simpler (3GPP urban macro path loss with a building-crossing "
   "term) and we do not call it a digital twin; the policy can use any model that predicts RSRP from a "
   "configuration record.")
H2("Measurement Planning and MDT")
Pp("Active learning, which chooses the next samples to label by how much they are expected to help, "
   "selects measurement locations for radio map reconstruction [@polyzos]. MDT "
   "coverage estimation depends on how well reports are positioned [@qureshi]. Our drive planning is simpler than "
   "active learning: it ranks roads by uncovered predicted service area weighted by historical traffic.")
H2("Public Data")
Pp("Testing an update needs repeated drives over the same streets across time, with multi-cell RSRP and "
   "positions. The Vienna 4G/5G drive-test dataset offers scanner RSRP with satellite positions on many days "
   "[@vienna]. DoNext [@donext] releases its mobile measurements without dates and times, which rules out "
   "chronological splits, and Berlin V2X [@berlin] covers one route over three days. We use Vienna.")

# =============================================================== III
H1("System Model and Problem")
H2("Fingerprint Database and Positioning")
Pp("The area is covered by a grid with points $\\bf{p}_g$, $g = 1, \\ldots, G$, spaced 10 m in simulation and "
   "20 m on real data. The database $\\bf{F}$ stores $F_{g,c}$, the RSRP of cell $c$ at point $g$ in dBm, or an "
   "empty entry if the cell is not heard there. A report $\\bf{r}$ holds the RSRP $r_c$ of up to eight cells; these cells "
   "form the reported set $\\bb{C}_{\\bf{r}}$, and $\\abs{\\bb{C}_{\\bf{r}}}$ is their number. The distance "
   "between the report and grid point $g$ is")
EQ("D_g(\\bf{r}) = \\frac{1}{\\abs{\\bb{C}_{\\bf{r}}}} \\sum_{c \\in \\bb{C}_{\\bf{r}}}{\\paren{r_c - F_{g,c}}^2}", "dist")
Pp("where an empty entry is replaced by $-130$~dBm, below the lowest level a handset reports. In words, "
   "$D_g$ is the mean squared difference, in dB², between the measured and the stored RSRP over the reported "
   "cells; a small $D_g$ means the report looks like what was stored at point $g$. The position estimate is the "
   "weighted mean of the $K = 5$ grid points with the smallest distance, collected in the set $\\bb{K}$:")
EQ("\\hat{\\bf{x}} = \\frac{\\sum_{g \\in \\bb{K}}{w_g \\bf{p}_g}}{\\sum_{g \\in \\bb{K}}{w_g}}, ~~ w_g = \\frac{1}{\\sqrt{D_g(\\bf{r})} + \\epsilon}", "knn")
Pp("Closer matches receive larger weights $w_g$, and the small constant $\\epsilon = 10^{-3}$ avoids "
   "division by zero when a report matches a point exactly. Ties are broken by grid index after rounding $D_g$ "
   "to $10^{-6}$. If no reported "
   "cell is known to the database, there is no fix. Availability (the share of reports with a fix) is reported "
   "separately, and a missing fix counts as a failure in success rates.")
H2("Change Events and Available Information")
Pp("A change event $E$ affects a set of cells $\\bb{C}_E = \\bb{N} \\cup \\bb{M}$, where $\\bb{N}$ holds new cells "
   "and $\\bb{M}$ reconfigured existing cells. After the event the operator has: the old database "
   "$\\bf{F}^{\\rm{old}}$; the configuration management (CM) record, which gives the position, azimuth, tilt and "
   "power of each cell before and after the event, with errors; a 3D building model; the set $\\bb{U}$ of unlabeled reports "
   "collected after the event; and, optionally, a budget of $B$ km of labeled driving. Faults that "
   "change a cell without a CM record, such as an antenna knocked out of alignment, are a third event type, "
   "handled by a drift monitor (Section IV-E).")
H2("Propagation Model")
Pp("In the simulator the true RSRP of cell $c$ at $\\bf{x}$ is")
EQ("P_c(\\bf{x}) = P_c^{\\rm{tx}} + A_c(\\bf{x}) - L_{\\rm{UMa}}(\\bf{x}) - \\fn{min}{\\paren{k_{\\rm{b}} N_c(\\bf{x}), L_{\\rm{max}}}} + \\beta_c + S_c(\\bf{x})", "truth")
Pp("All terms are in dB or dBm, so gains add and losses subtract. $P_c^{\\rm{tx}}$ is the transmit power per "
   "resource element (the smallest time-frequency unit of the LTE signal), $A_c$ the 3GPP sector antenna gain, which depends "
   "on azimuth and tilt, $L_{\\rm{UMa}}$ the urban macro (UMa) path loss of 3GPP TR 38.901 where line of sight (LoS, an unobstructed "
   "straight path) is found by stepping along the path from site to point and checking building heights [@tr38901], $N_c$ the number of building crossings, "
   "$k_{\\rm{b}} = 2$~dB per crossing capped at $L_{\\rm{max}} = 15$~dB, $\\beta_c$ a fixed per-cell bias with 2 dB "
   "standard deviation, and $S_c$ random shadowing whose values are similar at points less than about 50 m apart "
   "(the correlation distance), with a standard deviation of 4 dB in LoS and 6 dB in non-line of sight (NLoS). The operator's model $T_c(\\bf{x})$ has the same form with "
   "$k_{\\rm{b}} = 1$~dB, uses the erroneous CM record, and does not know $\\beta_c$ or $S_c$.")
H2("Problem Statement")
Pp("An update policy $\\pi$ maps the available information to a new database and a set of roads to drive. We "
   "seek the policy with the smallest expected positioning error on future reports from the changed area,")
EQ("\\fn{min}_{\\pi}{\\bb{E}\\brack{\\norm{\\hat{\\bf{x}}_{\\pi}(\\bf{r}) - \\bf{x}}_2}} ~~ \\rm{s.t.} ~~ L(\\pi) \\le B", "prob")
Pp("where $\\bf{x}$ is the user's true position, $\\hat{\\bf{x}}_{\\pi}(\\bf{r})$ the position estimated "
   "from report $\\bf{r}$ with the database produced by $\\pi$, $\\norm{\\cdot}_2$ the straight-line distance, "
   "$\\bb{E}[\\cdot]$ the average over future reports, and $L(\\pi)$ the kilometers of labeled driving the policy "
   "requests. In words: choose the policy whose estimates are on average closest to the truth without driving "
   "more than $B$ km. With $B = 0$ the policy must be label-free. The expectation cannot be computed at update time, so CAFU uses rules "
   "whose parameters are fixed on development data and checks each candidate with a label-free gate.")

# =============================================================== IV
H1("Coverage-Aware Update Policy")
Pp("Fig. {fig:fig1_framework} shows the policy and Algorithm 1 lists its steps. The rules act per changed cell, so one event can "
   "use different rules for different cells; a new site with down-tilted neighbors uses Rule 2 for the new cells "
   "and Rule 1 for the neighbors.")
FIG("fig1_framework.png", "Coverage-aware update policy (CAFU). Inputs (grey) are available after a change "
    "without new position labels. Each changed cell follows Rule 1 or Rule 2; new cells whose MDT coverage is "
    "below the threshold produce drive requests (green). Every candidate database is checked by the verification gate before installation.")
H2("Rule 1: Reconfigured Cells")
Pp("For a reconfigured cell $c \\in \\bb{M}$, the stored values are shifted by the change in antenna gain and "
   "power taken from the CM record:")
EQ("F_{g,c}^{\\rm{new}} = F_{g,c}^{\\rm{old}} + A_c^{\\rm{a}}(\\bf{p}_g) - A_c^{\\rm{b}}(\\bf{p}_g) + \\Delta P_c", "rule1")
Pp("where superscripts b and a denote before and after the change, and $\\Delta P_c$ is the change in "
   "transmit power. In words: keep the old stored value and add how much the antenna pattern and the power "
   "changed at that point. The rule keeps the shadowing and building effects "
   "already measured in $\\bf{F}^{\\rm{old}}$, which no propagation model reproduces, and needs neither a "
   "building model nor reports.")
H2("Rule 2: New Cells")
Pp("A new cell has no stored values, so its column is predicted by the propagation model. The model is first "
   "calibrated on the old database, which holds labeled RSRP of unchanged cells:")
EQ("\\tilde{T}_c(\\bf{x}) = T_c(\\bf{x}) + a + b N_c(\\bf{x}) + \\gamma_c", "calib")
Pp("The calibration adds three corrections to the model prediction $T_c$: a global offset $a$, an extra "
   "loss of $\\abs{b}$ dB per building crossed (the slope $b \\le 0$), and a per-cell offset $\\gamma_c$. They are "
   "fitted by least squares (minimizing the sum of squared differences) to the stored values of existing cells; a "
   "new cell takes the median offset of existing cells on the same carrier frequency. A model weight is tuned by "
   "two-fold cross-validation: the model is fitted on half of the cells, tested on the other half, and the halves "
   "are swapped. Site positions are also "
   "refined against the old database. The new column is $F_{g,c}^{\\rm{new}} = \\tilde{T}_c(\\bf{p}_g)$ in the "
   "affected area, defined as the grid points where a new cell is predicted above the reporting level or a "
   "reconfigured cell changes by more than 3 dB within 10 dB of the strongest cell.")
H2("MDT Coverage and Residual Learning")
Pp("Residual learning corrects $\\tilde{T}_c$ with unlabeled reports. The residual is the part of the measured "
   "RSRP that the calibrated model does not explain. Each report is placed with the updated "
   "database using only unchanged cells, by kNN for isolated reports (keeping the half whose $K$ nearest "
   "grid points are least spread out) and by hidden Markov model (HMM) map matching for time-ordered tracks, which "
   "finds the most likely sequence of grid points along a track [@newson]. Building entry "
   "loss and device bias shift every cell of a report by about the same amount, so the per-report offset")
EQ("o_i = \\fn{median}_{c \\in \\bb{C}_0}{\\paren{r_{i,c} - F_{\\hat{g}_i,c}}}", "off")
Pp("is removed, where $\\bb{C}_0$ is the set of unchanged cells and $\\hat{g}_i$ the grid point nearest to report "
   "$i$'s estimated position $\\hat{\\bf{x}}_i$. In words, $o_i$ is the typical amount by which report $i$ is "
   "weaker or stronger than the database on cells that did not change; the median (middle value) is used so that "
   "one unusual cell does not distort it. The residuals $r_{i,c} - o_i - \\tilde{T}_c(\\hat{\\bf{x}}_i)$ are "
   "learned by a GP, a regression method that assumes the residual varies smoothly in space, here over a length "
   "scale of 60 m [@rasmussen], or by a "
   "U-Net, the convolutional network of Section II, that maps building heights and the model map to a residual map, pretrained on 20 generated cities that "
   "are not used for testing.")
Pp("Learning is only useful where reports exist. We define the service area $\\bb{S}_c$ of a new cell as the "
   "affected grid points where $\\tilde{T}_c \\ge -110$~dBm. Let $\\bb{U}_c$ hold the confidently placed reports "
   "(those kept by the placement step above) that hear cell $c$, and let")
EQ("d_{g,c} = \\fn{min}_{i \\in \\bb{U}_c}{\\norm{\\bf{p}_g - \\hat{\\bf{x}}_i}_2}", "dnear")
Pp("be the distance from grid point $g$ to the nearest of these reports. The MDT coverage of cell $c$ is the "
   "share of its service area that has such a report within $R = 60$~m, the GP length scale:")
EQ("\\kappa_c = \\frac{1}{\\abs{\\bb{S}_c}} \\sum_{g \\in \\bb{S}_c}{\\bb{1}\\brack{d_{g,c} \\le R}}", "kappa")
Pp("where $\\abs{\\bb{S}_c}$ is the number of service-area points and the indicator $\\bb{1}[\\cdot]$ equals 1 "
   "when its condition holds and 0 otherwise. $\\kappa_c = 0$ means that no report lies near the cell's service "
   "area, and $\\kappa_c = 1$ means that every point has one nearby. $\\kappa_c$ uses no position labels. The "
   "policy applies learning to cell $c$ only if")
EQ("\\kappa_c \\ge \\kappa_0", "rule3")
Pp("and otherwise keeps Rule 2 and issues a drive request for the cell. The threshold $\\kappa_0$ was chosen from "
   "$\\{0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01\\}$ on development cities 10 to 14 with 100, 300, 1000 and 3000 "
   "unlabeled reports and test users of the mixed type described in Section V-A, by minimizing the mean "
   "median error; the value 1.01 means never learn. Section VI-A reports the outcome and how this choice was "
   "made.")
H2("Coverage-Gap Drive Planning")
Pp("When a budget $B > 0$ is available, candidate roads are cut into segments of 0.5 km. Segment $s$ receives "
   "the score")
EQ("q_s = \\sum_{j \\in s}{\\bb{1}\\brack{j \\in \\bb{A}} \\bb{1}\\brack{d_j > R} \\fn{log}{\\paren{1 + h_j}}}", "score")
Pp("where $j$ runs over the grid points of the segment, $\\bb{A}$ is the set of points where a new cell is predicted "
   "within 10 dB of the strongest old cell and above $-118$~dBm, $d_j$ is the distance to the nearest "
   "confidently placed report that hears a new cell, and $h_j$ is the number of historical reports at that grid "
   "point, a proxy for user traffic. In words, $q_s$ counts the points of the segment where a new cell "
   "matters and no report is nearby, and weights each by $\\fn{log}{\\paren{1 + h_j}}$ so that busy points count more "
   "without one very busy point dominating. Segments are driven in decreasing order of $q_s$ until the budget is used. "
   "The labeled measurements are added to the database, and the new-cell columns elsewhere are filled with "
   "$\\tilde{T}_c$ plus a GP residual fitted on the labeled reports when a cell has at least five of them.")
ALG("Algorithm 1: Coverage-aware fingerprint update (CAFU)",
    ["Input: $\\bf{F}^{\\rm{old}}$, CM record, building model, unlabeled reports $\\bb{U}$, budget $B$, thresholds $\\kappa_0$, $\\tau$",
     "1: Calibrate $\\tilde{T}$ on $\\bf{F}^{\\rm{old}}$ {eq:calib}; $\\bf{F} \\leftarrow \\bf{F}^{\\rm{old}}$",
     "2: for each reconfigured cell $c \\in \\bb{M}$: update column $c$ by Rule 1 {eq:rule1}",
     "3: for each new cell $c \\in \\bb{N}$: set column $c$ to $\\tilde{T}_c$ in the affected area",
     "4: place the reports of $\\bb{U}$ with unchanged cells; compute $\\kappa_c$ {eq:kappa}",
     "5: for each new cell with $\\kappa_c \\ge \\kappa_0$: add the learned residual to column $c$",
     "6: for each new cell with $\\kappa_c < \\kappa_0$: add a drive request",
     "7: if $B > 0$: rank segments by $q_s$ {eq:score}, drive in order up to $B$ km, add labels",
     "8: install $\\bf{F}$ if $\\rho \\le \\tau$ {eq:gate}; otherwise keep $\\bf{F}^{\\rm{old}}$"])
H2("Verification Gate and Drift Monitor")
Pp("Before installation, each candidate is checked on held-out unlabeled reports. Each report is placed with "
   "the candidate using unchanged cells, its offset {eq:off} is removed, and the median absolute difference $m$ "
   "between observed and stored RSRP of the changed cells is computed, giving $m_{\\rm{cand}}$ for the candidate "
   "and $m_{\\rm{stale}}$ for the old database. The candidate is installed if")
EQ("\\rho = \\frac{m_{\\rm{cand}}}{m_{\\rm{stale}}} \\le \\tau", "gate")
Pp("In words, $\\rho$ compares how well the candidate and the old (stale) database agree with fresh "
   "reports; $\\rho < 1$ means the candidate fits better, and $\\tau = 0.936$ requires it to reduce the "
   "mismatch by at least 6.4%. The value of $\\tau$ was frozen on development cities 10 to 14. Faults without a CM record are detected by a drift "
   "monitor. Drift here means a change in a cell's measured RSRP that has no CM record. The monitor tracks, per "
   "cell, the typical mismatch $s_c = \\fn{median}_i{\\abs{r_{i,c} - o_i - F_{\\hat{g}_i,c}^{\\rm{old}}}}$ "
   "(the median absolute difference between observed and stored RSRP after the "
   "offset is removed) and raises an alarm for the cell whose $s_c$ rises most, if the rise exceeds $\\delta$ ($0.50$~dB, or $1.50$~dB "
   "when the tested cell is left out of placement), with thresholds set on 30 healthy cities. The model then "
   "searches azimuth, tilt and power changes for the one that best explains the rise, and the estimated change "
   "enters Rule 1.")
H2("Complexity")
Pp("Rule 1 costs one antenna-gain evaluation per affected grid point and cell. Rule 2 costs one model "
   "prediction per grid point and new cell. Computing $\\kappa_c$ needs one nearest-neighbor query per service-"
   "area point against a k-d tree (a spatial index for fast nearest-point search) of report positions. Report placement dominates the cost, with one kNN search "
   "per report. The policy adds no training when learning is not selected.")

# =============================================================== V
H1("Evaluation Setup")
H2("Simulated Cities")
Pp("Table {tab:sim} lists the simulator settings. Each city is 1500 m × 1500 m with random buildings on a 10 m raster "
   "and hexagonal three-sector sites at 1.8 GHz. After a change, 3000 unlabeled reports are generated (40% "
   "indoor with entry loss drawn from a normal distribution with mean 15 dB and standard deviation 5 dB, 40% "
   "outdoor on tracks, 20% outdoor points), each with a device offset of 3 dB standard deviation; their "
   "positions are never used by any label-free method. Two events are tested; their labels E1 and E4 follow the event numbering of the released code. E1 adds a three-sector site near "
   "the center and down-tilts by 2° those neighboring cells within 700 m that face it. E4 changes the tilt "
   "(+4°), azimuth (+30°) and power (−6 dB) of three existing cells. Evaluation uses 1500 labeled "
   "(true-position) outdoor test reports in the truly affected area of each of 12 test cities (500 to 511). A second test set "
   "(mixed users) has 40% indoor users and device offsets. A low-volume run uses 300 unlabeled reports. A confirmation set of 12 "
   "further cities (600 to 611), generated after all thresholds were frozen, repeats E1 with outdoor and mixed "
   "test users.")
TAB("Simulator settings.",
    ["Parameter", "Value"],
    [["City, raster", "1500 m × 1500 m, 10 m"],
     ["Sites", "Hexagonal, 500 m spacing, 3 sectors, antenna height 30 m"],
     ["Carrier", "1.8 GHz"],
     ["Shadowing", "4 dB (LoS), 6 dB (NLoS), 50 m correlation"],
     ["Per-cell bias", "2 dB standard deviation"],
     ["Report noise, floor", "3 dB, −124 dBm, 1 dB steps, top 8 cells"],
     ["CM errors", "20 m position, 5° azimuth"],
     ["Old database", "Scanner survey, 2 passes"],
     ["Unlabeled reports", "3000 (300 in low-volume run)"],
     ["Test reports", "1500 per city, 12 test cities"],
     ["Confirmation cities", "600 to 611 (E1 only)"],
     ["Development cities", "10 to 14 (thresholds only)"]],
    [1700, 3300], key="sim")
H2("Vienna Protocol")
Pp("The Vienna dataset provides LTE scanner RSRP with satellite positions of about 4 m accuracy for three "
   "operators on 18 drive days, with site positions and azimuths estimated from the campaign [@vienna]. "
   "Buildings come from the city's open building model [@bkm]. No real network change is labeled in the data, so "
   "a change is created by hiding a site: every cell of an eNodeB (eNB, an LTE base station) is removed from the "
   "historical database, and the policy must add them back from the dataset's site record and from later drives "
   "used as unlabeled reports. Regions are 2 km × 2 km squares, chosen with candidate eNBs from historical "
   "data only. Splits are rolling-origin, meaning that the test day moves forward in time and only "
   "earlier days are used. Each of the last three later days with data serves in turn as the test day, and the "
   "update data are all later days strictly before it. A split is eligible if it has at least 50 test reports "
   "within 600 m of the hidden site (the affected area). Of 41 splits, 22 are eligible, covering 17 sites in five "
   "regions (16 of the sites belong to operator A), with test days 14 October 2024, 27 October 2024 and 8 "
   "February 2025. Errors are compared on common support, that is, on the test reports for which every compared "
   "method returns a fix.")
H2("Compared Policies")
Pp("Fixed label-free policies apply one technique to every changed cell: the stale database; the raw "
   "configuration delta everywhere (Rule 1 for reconfigured cells and the plain UMa prediction for new cells); "
   "the calibrated model everywhere (Rule 2 also for reconfigured cells); and the model with a GP or U-Net "
   "residual always applied (the always-GP and always-U-Net policies, “Model + GP always” and “Model + "
   "U-Net always” in the tables). A cell-ID "
   "baseline places the user at the site of the strongest reported cell [@ts36305]. Labeled references are a "
   "sparse GP from 50 labeled samples, a scoped re-survey of the affected area, and a whole-grid re-survey. On "
   "real data, drive planning is compared with roads chosen by predicted change (the number of segment points in "
   "$\\bb{A}$) and with five random road orders. As ablations of the learning step we evaluate the GP with a "
   "minimum of 20 or 5 reports, HMM placement of tracks, a two-parameter correction (a per-cell offset and a "
   "slope pooled across cells), and the GP with satellite positions for 10% or all of the update reports. As an "
   "alternative matcher we evaluate a neural network (NN): a multilayer perceptron (a fully connected network) "
   "that classifies a report into one of the 20 m × 20 m tiles of the area, fine-tuned after the change on an updated database and compared with an equal-budget control "
   "fine-tuned for the same number of steps on the old database. On real data we also report the UMa prior without "
   "the building model, and an all-data reference that adds every update-day measurement to the historical "
   "database. That reference also restores the hidden eNB's own historical measurements, which no real update "
   "would have, so it is an oracle upper bound (a reference that uses information unavailable in practice).")
H2("Metrics and Statistics")
Pp("Accuracy is the median horizontal error; we also report availability and the share of reports within "
   "100 m and 250 m, with a missing fix counted as a failure. Each comparison pairs two policies on the same cities "
   "or sites and reports a $p$-value, the probability of a difference at least as large as the observed one if the "
   "two policies were equally accurate; we call a difference significant when $p < 0.05$, and say that two "
   "policies are tied when it is not. Paired comparisons use the exact Wilcoxon signed-rank test over cities or "
   "sites, which ranks the per-city differences by size and checks whether the positive and negative ones balance "
   "[@wilcoxon]. On real data, sites in one region share drive days and are not independent, so the primary test "
   "is an exact sign-flip permutation test over region means: the sign of each region's mean gain is flipped in "
   "every possible way, and $p$ is the share of flips that give a total gain at least as large as the observed one "
   "[@good]. Equivalence within a 1 m margin is tested with two one-sided tests (TOST), which declare two policies "
   "equivalent when the 90% confidence interval of their mean difference lies inside $\\pm 1$~m [@schuirmann]. "
   "Detection rates carry exact binomial (Clopper–Pearson) 95% confidence intervals [@clopper]. To compare "
   "policies across settings, we use the gap of policy $\\pi$ to the best label-free policy,")
EQ("\\Delta_{\\pi} = \\bar{e}_{\\pi} - \\fn{min}_{\\pi' \\in \\Pi_0}{\\bar{e}_{\\pi'}}", "gap")
Pp("where $\\bar{e}_{\\pi}$ is the median error of $\\pi$ averaged over test cities and $\\Pi_0$ is the set of "
   "label-free update policies: the raw delta everywhere, the model everywhere, the model with a GP or U-Net "
   "residual always applied, and both versions of CAFU (Section VI-A). The stale database is left out because it is never the most accurate. $\\Delta_{\\pi} = 0$ means that $\\pi$ is the most "
   "accurate label-free policy in that setting. The share of the re-survey gain that a policy recovers is")
EQ("G = \\frac{\\bar{e}_{\\rm{stale}} - \\bar{e}_{\\pi}}{\\bar{e}_{\\rm{stale}} - \\bar{e}_{\\rm{full}}}", "rec")
Pp("where “full” denotes the whole-grid re-survey. $G = 0$ means no improvement over the stale database and "
   "$G = 1$ means that the policy is as accurate as a full re-survey.")

# =============================================================== VI
H1("Results")
H2("Threshold Selection on Development Cities")
Pp("The coverage threshold was selected twice, and we report both selections. The first used outdoor test "
   "users only. The mean median error over all report volumes was 24.9 m with $\\kappa_0 = 1.01$ (never learn) and "
   "26.2 m with $\\kappa_0 = 0$ (always learn), so learning was switched off. The mixed-user test of that version "
   "(Section VI-E) showed that this discarded a large gain for indoor users, so we repeated the selection on the "
   "same development cities with mixed test users, which match a real deployment better. The decision to repeat "
   "it was taken after those test results were seen. The threshold value, however, comes from development cities "
   "only, by a rule fixed before the sweep, and the test runs had already stored the result of every candidate "
   "value. The second selection gave $\\kappa_0 = 0.5$, with a mean of 88.5 m against 89.7 m for never learning and "
   "89.1 m for always learning. With this value, learning was applied where coverage was high (3000 reports, where "
   "it lowered the error by 5.6 m) and avoided at 300 reports, where always learning raised the error by 3.3 m. On "
   "the outdoor development tests, $\\kappa_0 = 0.5$ was 0.7 m worse than never learning. To guard against a "
   "choice fitted to the test cities, CAFU with $\\kappa_0 = 0.5$ was then run once on 12 fresh cities "
   "(Section VI-F). The first version is kept as an ablation, called outdoor-tuned CAFU. "
   "Fig. {fig:fig2_scenario_sim} shows why coverage depends on volume: with 300 reports the placed reports cover "
   "42% of the new cells' service area in city 500, and with 3000 reports 95%.")
FIG("fig2_scenario_sim.png", "Simulated city 500 after a new site (E1). Shaded: predicted service area of the "
    "new cells. Dots: unlabeled reports that hear a new cell, at their estimated positions. (a) 300 reports. "
    "(b) 3000 reports.")
H2("New Site (E1, Simulated)")
Pp("Table {tab:simres} and Fig. {fig:fig3_sim_cdf}(a) give the test results, and Fig. {fig:fig4_sim_regret} shows "
   "the gap of each label-free policy to the best one {eq:gap} in every simulated setting. With 3000 reports, "
   "the coverage of the new cells exceeds 0.5 in all 12 cities, so CAFU applies the U-Net residual to them. CAFU "
   "reaches 26.9 m against 34.6 m for the stale database, a gain of 7.7 m in 11 of 12 cities ($p = 0.0015$), and "
   "recovers 40% of the re-survey gain {eq:rec}. It is the most accurate label-free policy: 0.9 m better than the "
   "always-U-Net policy in all 12 cities ($p = 0.0005$), 2.1 m better than the always-GP policy (11 of 12, $p = 0.0015$), 3.3 m "
   "better than the model everywhere (9 of 12, $p = 0.027$) and 11.8 m better than the raw configuration delta "
   "everywhere (12 of 12, $p = 0.0005$), which gives the new cells a plain UMa prediction. The main difference "
   "from the always-U-Net policy is that CAFU keeps Rule 1 for the down-tilted neighbors instead of replacing their "
   "stored values by the model. Outdoor-tuned CAFU reaches 28.7 m, 1.9 m behind, not significantly (8 of 12 "
   "cities, $p = 0.23$). Cell-ID has a median error of 258.6 m.")
TAB("Median error (m) on simulated test cities 500 to 511, outdoor test users (mean over cities).",
    ["Policy", "E1 new site", "E4 reconfig."],
    [["Stale database", "34.6", "24.9"], ["Cell-ID", "258.6", "319.1"], ["UMa prior", "95.3", "40.5"],
     ["Raw configuration delta everywhere", "38.7", "17.0"], ["Model everywhere", "30.1", "18.1"],
     ["Model + GP always", "29.0", "18.1"], ["Model + U-Net always", "27.8", "18.1"],
     ["CAFU, outdoor-tuned ($\\kappa_0 = 1.01$)", "28.7", "17.0"], ["CAFU (proposed, $\\kappa_0 = 0.5$)", "26.9", "17.0"], ["Sparse GP, 50 labels", "40.3", "20.5"],
     ["Scoped re-survey", "17.2", "18.1"], ["Whole-grid re-survey", "15.1", "17.0"],
     ["NN, equal-budget control", "30.4", "20.5"], ["NN, trained on updated DB", "23.5", "16.5"]],
    [2840, 1100, 1100],
    "Lowest label-free values: CAFU in E1 (26.9 m) and CAFU and the raw delta in E4 (17.0 m, identical by "
    "construction). E4 has no new cell, so "
    "residual learning does not run there, and both learning rows equal the model everywhere. "
    "NN: neural-network tile classifier (Section VI-D), trained on the model + U-Net database in E1 and on the model "
    "database in E4.", key="simres")
FIG("fig3_sim_cdf.png", "Empirical cumulative distribution function (CDF) of the positioning error, that is, the "
    "share of test reports with an error at or below each value, on the simulated test cities (12 cities pooled, "
    "outdoor users). (a) New site (E1): the stale database, three fixed policies, CAFU and the whole-grid "
    "re-survey; CAFU and the always-U-Net policy nearly coincide, and CAFU's median error is 0.9 m lower. "
    "(b) Reconfiguration (E4): CAFU coincides with the re-survey; the raw delta equals CAFU and is not drawn.")
FIG("fig4_sim_regret.png", "Gap of each label-free policy, including outdoor-tuned CAFU (hollow circle), "
    "to the best of them in five simulated settings (mean over 12 test cities); 0 marks the best policy in that "
    "setting. E1 3000 and E1 300: new site with 3000 or 300 unlabeled reports. E4: reconfiguration, where the "
    "learning policies equal the model everywhere and the raw delta and both CAFU versions coincide. Left: outdoor "
    "test users; right: 40% indoor test users with device offsets.")
H2("Reconfiguration (E4, Simulated)")
Pp("With only reconfigured cells, CAFU applies Rule 1 and equals the raw configuration delta (17.0 m). It is "
   "1.1 m better than the model everywhere in all 12 cities ($p = 0.0005$). Against the whole-grid re-survey the "
   "mean difference is −0.06 m, and TOST with a 1 m margin gives a 90% interval of −0.46 to 0.34 m "
   "($p = 0.0007$), so CAFU is equivalent to a re-survey within 1 m (Fig. {fig:fig3_sim_cdf}(b)). Fig. {fig:fig4_sim_regret} "
   "summarizes both events. Every fixed policy falls behind in at least one of them: the raw delta everywhere is "
   "11.8 m behind in E1 and even worse than the stale database, the model everywhere is 3.3 m behind in E1 and "
   "1.1 m in E4, and the two learning policies are 0.9 m and 2.1 m behind in E1 and 1.1 m in E4. CAFU is the most "
   "accurate in both events.")
H2("Neural-Network Positioning")
Pp("The NN matcher trained on the updated database reaches 23.5 m in E1, against 30.4 m for its equal-budget "
   "control, a gain of 6.9 m in all 12 cities ($p = 0.0005$). It is 15.2 m better than kNN on the raw "
   "configuration delta (12 of 12 cities) and 3.4 m better than CAFU with kNN (26.9 m). In E4 it reaches 16.5 m, "
   "not significantly different from kNN on the raw delta ($p = 0.092$). On Vienna the picture reverses: the NN "
   "trained on the updated database has a median error of 265.2 m, against 160.0 m for kNN on CAFU's database "
   "(kNN better at 16 of 17 sites, $p < 0.001$; regions $p = 0.125$). Fine-tuning on the updated database still "
   "gains 9.2 m over its control (11 of 17 sites, $p = 0.15$), so the update itself is useful, but a tile "
   "classifier needs training data in the tiles where users are, which the sparse real drives do not provide. "
   "The NN is a matcher that can use any updated database; it complements the update policy rather than "
   "replacing it.")
H2("Report Volume, Mixed Users and Model Mismatch")
Pp("With only 300 unlabeled reports (mean coverage 0.34), coverage reaches 0.5 in 2 of the 12 cities, and "
   "CAFU learns only there. It reaches 30.0 m and is more accurate than every fixed label-free policy "
   "(Fig. {fig:fig4_sim_regret}): 1.2 m better than the model everywhere (10 of 12 cities, $p = 0.0068$), 2.4 m "
   "better than the always-U-Net policy (11 of 12, $p = 0.001$) and 3.2 m better than the always-GP policy (11 of 12, "
   "$p = 0.0024$). In the two cities where it learned, the error rose, so CAFU is 0.3 m behind outdoor-tuned CAFU "
   "at this volume, not significantly ($p = 0.5$).")
Pp("Indoor users matter most for positioning that must continue from outdoors to indoors. With 40% indoor test "
   "users and device offsets, every policy has larger errors (stale 102.8 m in E1 and 85.8 m in E4). In E1, CAFU "
   "learns in all 12 cities and reaches 83.1 m. It is 2.7 m better than the always-U-Net policy (12 of 12 cities, "
   "$p = 0.0005$), 7.0 m better than the always-GP policy (12 of 12, $p = 0.0005$), 12.3 m better than the model everywhere "
   "(11 of 12, $p = 0.001$) and 8.9 m better than outdoor-tuned CAFU, which never learns (10 of 12, $p = 0.0068$). "
   "In E4, CAFU is again the most accurate label-free policy (64.3 m, equal to the raw delta), 4.0 m better than "
   "the model everywhere (11 of 12 cities, $p = 0.005$) and not different from the whole-grid re-survey "
   "($p = 0.38$). Over the five simulated settings, the largest gap of CAFU to the best label-free policy is "
   "0.3 m (at 300 reports, to its own outdoor-tuned version), against 4.0 m for the always-U-Net policy, 7.0 m for the "
   "always-GP policy, 8.9 m for outdoor-tuned CAFU and 12.3 m for the model everywhere.")
Pp("The simulator's true propagation can also differ from the operator's model. In the preliminary benchmark on the same simulator (cities 500 to 508), we replaced the "
   "true propagation by UMa without buildings, by a model in which 25% or 50% of the antenna gain ignores tilt and azimuth, "
   "and by COST-231 Hata path loss, an empirical urban formula [@cost231]. The gain over stale of the model-based update with learning stayed "
   "significant in E4 for every family (9 of 9 cities, $p = 0.004$). In E1 it was significant for UMa without "
   "buildings (6.2 m, $p = 0.027$) and COST-231 (8.5 m, $p = 0.008$), but not for the steering-insensitive "
   "families (3.7 m and 2.6 m, $p = 0.13$), as Fig. {fig:fig_sim_stress} shows.")
FIG("fig_sim_stress.png", "Gain over the stale database of the model-based update with learning when the "
    "simulator's true propagation differs from the operator's model (simulated, nine cities per family). \u201cInsensitive\u201d: "
    "share of the antenna gain that does not follow tilt and azimuth.")
H2("Confirmation on Fresh Cities (Simulated)")
Pp("CAFU with $\\kappa_0 = 0.5$ was run once on cities 600 to 611, which played no part in any choice. Table "
   "{tab:confirm} gives the results for a new site (E1) with 3000 unlabeled reports. Coverage exceeded 0.5 in all "
   "12 cities, so CAFU learned everywhere. With outdoor test users, CAFU reaches 28.5 m and is better than every "
   "fixed label-free policy: by 0.8 m over the always-U-Net policy (11 of 12 cities, $p = 0.0024$), 1.8 m over the GP "
   "always (10 of 12, $p = 0.0049$), 4.5 m over the model everywhere (10 of 12, $p = 0.012$) and 9.5 m over the raw "
   "delta everywhere (9 of 12, $p = 0.021$). It gains 5.2 m over the stale database (9 of 12, $p = 0.016$) and is "
   "2.7 m better than outdoor-tuned CAFU, not significantly (9 of 12, $p = 0.092$). With mixed test users, CAFU "
   "reaches 85.5 m: 2.1 m better than the always-U-Net policy (9 of 12, $p = 0.027$), 6.4 m better than the always-GP policy "
   "(11 of 12, $p = 0.0049$), 15.5 m better than the model everywhere (12 of 12, $p = 0.0005$) and 12.3 m better "
   "than outdoor-tuned CAFU (12 of 12, $p = 0.0005$). The ordering found on cities 500 to 511 holds on the fresh "
   "cities.")
TAB("Confirmation on fresh simulated cities 600 to 611: median error (m) after a new site (E1), 3000 unlabeled "
    "reports (mean over 12 cities).",
    ["Policy", "Outdoor users", "40% indoor users"],
    [["Stale database", "33.7", "98.0"], ["Raw configuration delta everywhere", "37.9", "124.4"],
     ["Model everywhere", "33.0", "101.0"], ["Model + GP always", "30.3", "91.8"],
     ["Model + U-Net always", "29.3", "87.6"], ["CAFU, outdoor-tuned ($\\kappa_0 = 1.01$)", "31.2", "97.7"],
     ["CAFU (proposed, $\\kappa_0 = 0.5$)", "28.5", "85.5"], ["Whole-grid re-survey", "15.0", "53.9"]],
    [2840, 1100, 1100],
    "Lowest label-free value in both columns: CAFU. The threshold was frozen before these cities were generated.",
    key="confirm")
H2("Unreported Faults (Simulated)")
Pp("Table {tab:drift} gives drift detection on ten test cities per case. Azimuth faults of 40° are found on the right "
   "cell in all ten cases by both detectors, and the update lowers the median error from 36.1 m to 21.6 m "
   "($p = 0.002$), close to re-survey (20.2 m). Tilt faults of 5° are harder: the standard detector finds six "
   "and improves the error from 29.8 m to 26.3 m ($p = 0.03$); the leave-one-out detector finds three, and its "
   "improvement is not significant ($p = 0.25$). Neither detector raised an alarm in ten unchanged cities.")
TAB("Drift detection on 10 simulated test cities per case; 95% Clopper–Pearson intervals in parentheses.",
    ["Case", "Standard, 0.50 dB", "Leave-one-out, 1.50 dB"],
    [["Azimuth +40°", "10/10 (0.69–1.00)", "10/10 (0.69–1.00)"],
     ["Tilt +5°", "6/10 (0.26–0.88)", "3/10 (0.07–0.65)"],
     ["Control (false alarms)", "0/10 (0.00–0.31)", "0/10 (0.00–0.31)"]],
    [1640, 1700, 1700], key="drift")
H2("Hidden Site on Real Data (Vienna)")
Pp("Table {tab:real} summarizes the 22 eligible splits. With no labeled budget, CAFU on Vienna uses Rule 2 for the "
   "hidden cells (there are no reconfigured cells). The coverage of the hidden cells never reaches "
   "$\\kappa_0 = 0.5$ (Section VI-I), so CAFU applies no learning on any real split. The stale database returns a fix for 82% of test reports in "
   "the affected area; CAFU restores availability to 100% and raises the share within 250 m from 0.53 to 0.68. On "
   "common support the median error falls from 176.6 m to 160.0 m, a site-level gain of 16.6 m (10 of 17 sites, "
   "$p = 0.045$). The prespecified region-level test gives a mean gain of 20.2 m in four of five regions with "
   "$p = 0.19$; with five regions the smallest attainable $p$ is 0.0625, and the result is not significant. "
   "Fig. {fig:fig5_real_sites} shows the sites and Fig. {fig:fig6_real_service} the service metrics. Always "
   "applying the U-Net residual gives a slightly lower median (159.4 m against 160.0 m), a difference that is not "
   "significant (Section VI-I).")
Pp("Cell-ID gives context for the size of these errors. Cell-ID has availability 0.70 (some cells have no site "
   "record) and places 7% of reports within 100 m. On the reports where both return a fix, CAFU is 95.1 m better "
   "(15 of 17 sites, $p = 0.003$; regions $p = 0.0625$, five of five better).")
TAB("Hidden-site experiment, Vienna, affected area (22 splits, 17 sites, 5 regions).",
    ["Policy", "Median (m)", "Avail.", "≤100 m", "≤250 m"],
    [["Stale database", "176.6", "0.82", "0.30", "0.53"],
     ["CAFU (Rule 2; $\\kappa_c < \\kappa_0$, no learning)", "160.0", "1.00", "0.36", "0.68"],
     ["Model + U-Net always", "159.4", "1.00", "0.36", "0.68"],
     ["UMa prior, no buildings", "164.9", "1.00", "0.34", "0.69"],
     ["All-data reference (oracle)", "131.9", "1.00", "0.44", "0.74"],
     ["Cell-ID (own support)", "277.9", "0.70", "0.07", "0.31"]],
    [1900, 880, 700, 760, 760],
    "Medians on common support of each policy with the stale database; cell-ID versus CAFU on their own common "
    "support (CAFU 182.8 m there). The oracle re-inserts the hidden eNB's historical measurements. CAFU and the "
    "always-U-Net policy do not differ significantly ($p = 0.63$).", key="real")
Pp("Rule 2 does not need the 3D building model on these data. The UMa prior without buildings gains 11.7 m over "
   "stale (9 of 17 sites, $p = 0.16$), and the calibrated model with buildings is 4.9 m better than the UMa prior, "
   "not significantly (10 of 17 sites, $p = 0.19$; regions $p = 0.50$). The oracle reference reaches 131.9 m, so "
   "about 28 m separate CAFU from what complete knowledge of the hidden site would give.")
Pp("Two further checks show where the gain holds. Over the whole region rather than the affected area (19 sites, six regions), "
   "CAFU does not change accuracy: 127.5 m for stale against 128.4 m ($-0.9$~m, $p = 0.98$), while availability "
   "rises from 0.94 to 1.00 and is higher at 18 of 19 sites. The gain also depends on the eligibility threshold "
   "(Table {tab:elig}): it is significant at site level from 25 to 100 test reports per split, never at region "
   "level, and both vanish at 200 reports, where only nine sites in two regions remain.")
TAB("Hidden-site gain of CAFU over stale versus the eligibility threshold (Vienna, affected area).",
    ["Min. test reports", "Sites", "Regions", "Gain (m)", "p site", "p region"],
    [["25", "18", "5", "14.8", "0.030", "0.0625"], ["50", "17", "5", "16.6", "0.045", "0.19"],
     ["100", "15", "5", "20.8", "0.015", "0.19"], ["200", "9", "2", "7.0", "0.36", "0.50"]],
    [1000, 680, 760, 800, 860, 900], key="elig")
FIG("fig5_real_sites.png", "Median error per hidden site before (stale) and after CAFU (Vienna, affected area, "
    "common support; sites ordered by stale error).")
FIG("fig6_real_service.png", "Availability and share within 250 m in the affected area (Vienna), averaged over "
    "sites. A missing fix counts as a failure.")
H2("Coverage Explains When Learning Can Help")
Pp("Across all 41 real splits, the MDT coverage of the hidden cells by later drives has a median of 0.044 and a "
   "maximum of 0.24, against 0.95 in the simulated test cities with 3000 reports. Fig. {fig:fig7_kappa_gain} plots the error change "
   "from learning against coverage for every simulated city and every eligible real split. The dashed line marks $\\kappa_0 = 0.5$: every simulated "
   "test city with 3000 reports lies above it and every real split far below it. In simulation, learning "
   "changes the median error by between \u221213.2 m and +5.6 m and raises it in 28 of 44 cases. On real data, the "
   "change is exactly zero in 15 of the 22 splits, because no new cell reaches the 20 placed reports that the "
   "learner needs; in the others it ranges from \u221270.4 m to +18.3 m. Averaged over sites, learning lowers the "
   "error by 0.6 m relative to CAFU (better at 2 sites, worse at 2, equal at 13; $p = 0.63$). At low coverage, "
   "learning is unreliable rather than consistently harmful, and the policy does not apply it. These error "
   "changes compare always learning with never learning, for every simulated city with outdoor test users.")
Pp("Table {tab:ablate} lists the learning variants on the 17 real sites. None is significantly better or "
   "worse than CAFU without learning; the GP variants are 1.5 m to 5.6 m worse on average. Giving the learner true satellite "
   "positions for every update report does not help either (3.1 m worse), so the limit is where the reports are, "
   "not how well they are placed. Two direct measurements agree with $\\kappa$. Of 148 new-cell fits across "
   "splits, the median number of usable reports is zero, and only 21 reach the 20 that the GP needs (44 with HMM "
   "placement). A median of 10.6% of affected test reports lie within 60 m of an update report that hears a new "
   "cell, and 8 of the 22 splits have none.")
TAB("Learning variants on real data (Vienna, 17 sites, affected area, common support).",
    ["Variant", "Median (m)", "vs CAFU (m)", "Better/worse/equal", "p"],
    [["CAFU (no learning)", "160.0", "\u2013", "\u2013", "\u2013"],
     ["+ GP, min. 20 reports", "162.5", "\u22122.5", "1/4/12", "0.125"],
     ["+ GP, min. 5 reports", "165.7", "\u22125.6", "2/6/9", "0.15"],
     ["+ GP, HMM tracks", "162.7", "\u22122.7", "1/5/11", "0.094"],
     ["+ two-parameter", "161.5", "\u22121.5", "3/6/8", "0.36"],
     ["+ GP, GNSS on 10%", "162.2", "\u22122.2", "0/3/14", "0.25"],
     ["+ GP, GNSS on all", "163.1", "\u22123.1", "1/5/11", "0.094"],
     ["+ U-Net", "159.4", "+0.6", "2/2/13", "0.63"]],
    [1540, 760, 820, 1140, 740],
    "Negative values: worse than CAFU. Better/worse/equal counts sites relative to CAFU; exact Wilcoxon p.",
    key="ablate")
FIG("fig7_kappa_gain.png", "Error change caused by residual learning versus MDT coverage of the new cells. "
    "Negative values mean learning helped. Simulated development and test cities (E1, outdoor test users) and "
    "real Vienna splits. Dashed line: the frozen threshold $\\kappa_0 = 0.5$.")
H2("Newly Observed eNB on Real Data")
Pp("In a second real case, an eNB of operator C is first detected on 8 February 2025 (its commissioning date is not "
   "known). Here no site record is used: the site position is estimated from the reports that hear the new cells. "
   "Over five splits in one region, the position could be estimated in four, from one to three reports each, and "
   "no new cell had more than four usable reports. No label-free variant moved the median error by more than "
   "3.1 m from the stale database. Without a configuration record and with this little data, no update method "
   "can act.")
H2("Coverage-Gap Drive Planning on Real Data")
Pp("Table {tab:drive} and Fig. {fig:fig8_real_drive} report the drive-planning test on the 22 eligible splits. The update days offer a median "
   "of 14.8 km of driving. The drive arms start from a model fill over the whole region (165.2 m with no driving), "
   "which differs from Rule 2's affected-area fill (160.0 m), so Fig. {fig:fig8_real_drive} compares road-selection rules on equal "
   "terms but not with Table {tab:real}. Labeling all update drives gives 149.6 m. With 0.5 to 2 km, coverage-gap roads "
   "are about 2 m better than random roads on average, not significantly (best case 1 km: 9 of 17 sites, "
   "$p = 0.24$; regions $p = 0.125$). At 4 km random roads are 2.1 m better. Coverage-gap roads beat "
   "predicted-change roads at 1 km and 2 km at site level ($p = 0.047$ and $p = 0.027$), but not at region level "
   "($p = 0.125$ and $p = 0.25$). The coverage-gap score therefore does not choose better roads than chance.")
TAB("Median error (m) on common support versus labeled driving budget (Vienna, 22 splits, 17 sites).",
    ["Budget", "Coverage gap", "Predicted change", "Random (mean)"],
    [["0 km (model fill)", "165.2", "165.2", "165.2"], ["0.5 km", "160.8", "160.7", "162.8"],
     ["1 km", "158.0", "161.5", "160.3"], ["2 km", "152.6", "156.8", "154.9"], ["4 km", "153.8", "153.9", "151.7"],
     ["All update drives", "149.6", "149.6", "149.6"]],
    [1500, 1180, 1180, 1180], key="drive")
FIG("fig8_real_drive.png", "Median error versus labeled driving budget for three road-selection rules (Vienna, "
    "22 splits, common support).")

# =============================================================== VII
H1("Discussion and Limitations")
Pp("The results support three parts of CAFU and do not support one. Selecting the rule by change type is "
   "supported: in simulation CAFU is more accurate than every fixed label-free policy after a new site, for "
   "outdoor and mixed users and on fresh cities, and ties the best after a reconfiguration; on real data its model "
   "rule restores availability, which the stale database cannot. The coverage gate is supported: with "
   "$\\kappa_0 = 0.5$ the policy learns where reports cover the new cells (all simulated cities with 3000 reports) "
   "and does not learn where they do not (10 of 12 cities with 300 reports, and every real split). The threshold "
   "depends on the user mix used to set it: tuned on outdoor users only, it switched learning off and lost 8.9 m "
   "with indoor users, so it should be set on a user mix that matches the deployment. Coverage-gap drive planning "
   "is not better than random roads on real data. Among the baselines, the NN matcher trained on the updated "
   "database is the most accurate in simulation but fails on the sparse real drives, and the 3D building model "
   "adds no significant accuracy over the UMa prior on real data.")
Pp("The study has six limitations. First, in the simulator the operator's model has the same form as the true propagation, "
   "which favors Rule 2. Second, real changes are emulated by hiding a site that existed, so the site record is the dataset's own "
   "estimate, and real reconfigurations and faults could not be tested. Third, the real validation is outdoor only: "
   "the reports come from scanners on vehicles, so the indoor results rest on simulation. Fourth, 16 of the 17 real sites belong to one operator in one city, and with "
   "five regions the region-level test has little power. Fifth, the drive arms use a different model fill from "
   "Rule 2, which limits comparison between Tables {tab:real} and {tab:drive}. Sixth, the coverage threshold was re-tuned on mixed users after the first test "
   "results were known; the fresh cities address this in simulation, but no real split reached the threshold, so "
   "the benefit of learning on real data is untested. Building changes are outside the "
   "scope: an earlier test that used an oracle building footprint measured the value of a perfect building "
   "detector, not of any sensing method, and is not reported here. Integrated sensing and communication (ISAC) "
   "in 6G could supply such environment updates from the network itself [@elnisac].")

# =============================================================== VIII
H1("Conclusion")
Pp("We proposed a coverage-aware policy that updates a cellular fingerprint database per changed cell: the "
   "configuration delta for reconfigured cells, a calibrated propagation model for new cells, learning only where "
   "unlabeled reports cover the new cell, and drive requests elsewhere. With thresholds set on development cities "
   "with mixed users, the policy is the most accurate label-free option in simulation after a new site, for "
   "outdoor and mixed users and on fresh cities, and is equivalent to a re-survey after a reconfiguration. On real "
   "data it restores availability and lowers the median error at site level, without region-level significance. "
   "Unlabeled drives covered a median of 4% of new-cell service areas, too little for learning, and coverage-gap "
   "drive planning was no better than random roads. Future work should test real reconfigurations with handset "
   "reports and timestamps, test the coverage gate on real data dense enough to trigger it, and use 6G ISAC "
   "sensing to detect environment changes that have no configuration record [@elnisac].")

H1("Data and Code Availability")
Pp("All data are public or simulated; no operator data are used. The simulator, policy, experiment scripts, "
   "per-split results, figure scripts and a claim-checking script are in the repository "
   "github.com/ayelnashar/cafu-fpsim, which will be made public on acceptance and is available to reviewers on "
   "request. The Vienna dataset [@vienna] and the building model [@bkm] are available under CC BY 4.0.")

ACK = ("The author thanks the authors of the Vienna 4G/5G Drive-Test Dataset for releasing it openly. Claude "
       "(Anthropic) was used to assist with code development, data analysis and language editing; the author "
       "designed the study, checked every result and takes full responsibility for the content.")

FOOTNOTE = [
    "This work used only public and simulated data; no operator data were used. (Corresponding author: Ayman Elnashar.)",
    "Ayman Elnashar is with the Department of Computer and Information Engineering, Khalifa University, Abu Dhabi, "
    "United Arab Emirates (e-mail: ayman.elnashar@ku.ac.ae), and also with etisalat UAE, United Arab Emirates "
    "(e-mail: ayelnashar@etisalat.ae).",
    "Color versions of one or more of the figures in this article are available online at http://ieeexplore.ieee.org",
]

RUNNING_HEAD = "ELNASHAR: COVERAGE-AWARE FINGERPRINT UPDATE FOR CELLULAR LOCATION-BASED SERVICES"
AUTHOR_LINE = ("Ayman Elnashar", "Senior Member, IEEE")
BIO = [
    ("Ayman Elnashar", "Senior Member, IEEE", " received the Ph.D. degree from the University of Birmingham, "
     "Birmingham, U.K., in 2011."),
    ("", "", "He is currently Vice President of Technology Strategy, Architecture and Innovation with etisalat UAE, "
     "and an Adjunct Professor with the Department of Computer and Information Engineering, Khalifa University, "
     "Abu Dhabi, UAE, and with Canadian University Dubai, Dubai, UAE. He previously held teaching positions with "
     "Mansoura University and Alexandria University, Egypt. He is the author of several reference books on wireless "
     "communications published by Wiley. His research interests include cellular positioning, robust adaptive "
     "beamforming, integrated sensing and communication for 6G, and cloud computing."),
]
