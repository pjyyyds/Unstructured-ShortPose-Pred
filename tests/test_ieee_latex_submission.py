"""Structural, bibliographic, figure, and SHA-256 JSON consistency tests for IEEEtran main.tex."""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest
import zipfile

from scripts.build_overleaf_bundle import build_overleaf_zip


class TestIeeeLatexSubmission(unittest.TestCase):
    def test_latex_syntax_environments_citations_and_refs(self) -> None:
        root = Path(__file__).resolve().parents[1]
        tex_path = root / "paper" / "ieee_tits_latex" / "main.tex"
        bib_path = root / "paper" / "ieee_tits_latex" / "references.bib"
        tex = tex_path.read_text(encoding="utf-8")
        bib = bib_path.read_text(encoding="utf-8")

        self.assertTrue(tex.isascii(), "main.tex must remain pure ASCII for portable pdfLaTeX")
        self.assertTrue(bib.isascii(), "references.bib must remain pure ASCII for BibTeX")

        # Strip unescaped % line comments before structural counting
        lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines()]
        clean = "\n".join(lines)
        self.assertEqual(clean.count("{"), clean.count("}"), "Unbalanced curly braces in main.tex")

        # Balanced \begin{env} ... \end{env} stack
        stack: list[str] = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack, f"Unmatched \\end{{{env}}}")
                top = stack.pop()
                self.assertEqual(top, env, f"Environment mismatch: \\begin{{{top}}} vs \\end{{{env}}}")
        self.assertEqual(stack, [], f"Unclosed environments: {stack}")

        # Balanced inline $...$ delimiters (ignoring \$)
        inline_dollars = len(re.findall(r"(?<!\\)\$", clean))
        self.assertEqual(inline_dollars % 2, 0, f"Odd number of inline $ delimiters: {inline_dollars}")

        # Every \cite{...} resolves in references.bib and every bib key is cited
        bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
        cited_keys: set[str] = set()
        for grp in re.findall(r"\\cite\{([^}]+)\}", clean):
            for k in grp.split(","):
                cited_keys.add(k.strip())
        self.assertEqual(cited_keys - bib_keys, set(), f"Missing BibTeX keys: {cited_keys - bib_keys}")
        self.assertEqual(bib_keys - cited_keys, set(), f"Uncited BibTeX keys: {bib_keys - cited_keys}")

        # Every \ref / \eqref matches a \label
        labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
        self.assertEqual(refs - labels, set(), f"Unresolved \\ref/\\eqref labels: {refs - labels}")

    def test_latex_metrics_match_verified_jsons_and_overleaf_zip(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = root / "results"
        tex = (root / "paper" / "ieee_tits_latex" / "main.tex").read_text(encoding="utf-8")

        self.assertNotIn("0.26\\%", tex, "Retracted mis-centered polyline rate must not appear")

        anch_raw = json.loads((res / "pinns_short_disp_hardq_anchor_corrected_v2_5seed_verified.json").read_text())
        anch = anch_raw.get("report", anch_raw)
        m0a = anch["strata"]["all_1482"]["models"]["M0_anchor"]["site_equal"]
        cv_323 = anch["strata"]["first_short_323"]["models"]["CV"]["site_equal"]
        self.assertIn(f"{m0a['ade1_m']:.4f} / {m0a['fde1_m']:.4f}", tex)
        self.assertIn(f"{cv_323['ade1_m']:.4f} / {cv_323['fde1_m']:.4f}", tex)

        m03 = json.loads((res / "ppt_mainline_o2_m0_m3_corrected_v3_5seed_verified.json").read_text()).get("report")
        c_ws = m03["fixed_predictor_split_conformal"]["within_site_clip_split_fixed_3site_predictor"]
        c_12 = m03["fixed_predictor_split_conformal"]["cross_site_12pair_fixed_2site_predictor_no_retrain"]
        self.assertIn(f"{c_ws['90']['u6_cov'] * 100:.2f}\\%", tex)
        self.assertIn(f"{c_ws['95']['u6_cov'] * 100:.2f}\\%", tex)
        self.assertIn(f"{c_12['90']['u6_cov'] * 100:.2f}\\%", tex)
        self.assertIn(f"{c_12['95']['u6_cov'] * 100:.2f}\\%", tex)

        t4 = json.loads((res / "wave18_t4_latency_and_monotonic_gate_5seed_verified.json").read_text())
        b12 = t4["hardware_profile"]["batch_sizes"]["B12"]
        rho_mp = t4["pinns_monotonic_gate_1482"]["gate_audit"]["M1_mono_q"]["spearman_gate_vs_q1_valid_joint_ratio"]
        self.assertIn(f"+{rho_mp:.4f}", tex)
        self.assertIn(f"{b12['O2_M2b_conflict_gate']['p50_ms']:.3f} / {b12['O2_M2b_conflict_gate']['p95_ms']:.3f}", tex)

        w19_ext = json.loads((res / "wave19_dut_imptc_conflict_and_conformal_5seed_verified.json").read_text())
        dut_cf = w19_ext["dut_3066_zero_shot"]["zero_retrain_split_conformal"]["cross_group_ordered_pairs_no_retrain"]["M2b_ttc_conflict_gate"]
        imp_cf = w19_ext["imptc_564_zero_shot"]["zero_retrain_split_conformal"]["cross_group_ordered_pairs_no_retrain"]["M2b_ttc_conflict_gate"]
        self.assertIn(f"{dut_cf['90']['cov_u6'] * 100:.2f}\\% / {dut_cf['95']['cov_u6'] * 100:.2f}\\%", tex)
        self.assertIn(f"{imp_cf['90']['cov_u6'] * 100:.2f}\\% / {imp_cf['95']['cov_u6'] * 100:.2f}\\%", tex)

        w19_ac = json.loads((res / "wave19_adaptive_conformal_12_and_72pair_5seed_verified.json").read_text())
        jc_hyb = w19_ac["jrdb_72pair_adaptive_conformal"]["cross_group_ordered_pairs_fixed_predictor_no_retrain"]
        w20_d = json.loads((res / "wave20_decoupled_m2b_m3_synergy_5seed_verified.json").read_text())
        dec_p = w20_d["pinns_4site_loso_1482"]["strata"]["all_1482"]["models"]["U_M3_decoupled_platt_rerank"]
        dec_ap = w20_d["pinns_4site_loso_1482"]["decoupled_action_platt_inner_opt_thr"]["group_equal"]["macro_ap"]
        self.assertIn(f"{dec_p['group_equal_ade1_m']:.4f} / {dec_p['group_equal_fde1_m']:.4f}", tex)
        self.assertIn(f"{dec_ap:.4f}", tex)
        self.assertIn(f"{jc_hyb['90']['M3_speed_spread_scaled']['u6_cov'] * 100:.2f}\\% / {jc_hyb['95']['M3_speed_spread_scaled']['u6_cov'] * 100:.2f}\\%", tex)

        w23_p = json.loads((res / "wave23_pinns_video_audit_and_6slot_ranker_5seed_verified.json").read_text())
        cm_p = w23_p["pinns_4site_loso"]["strata"]["all_1482"]["models"]["S6_Full_CondMedoid"]
        w23_j = json.loads((res / "wave23_jaad_autopose_and_isofpr_leadtime_5seed_verified.json").read_text())
        com_st = w23_j["jaad2_sliding_isofpr_leadtime_5seed"]["iso_test_fpr"]["fpr_0p050"]["locked_test_all_events"]["apple_to_apple_pairs"]["autopose_vs_kin_only"]["Start"]["common_hit_lead_diff_ms_mean"]
        self.assertIn(f"{cm_p['ade1_full_m']:.4f} / {cm_p['fde1_full_m']:.4f}", tex)
        self.assertIn(f"+{com_st:.1f}", tex)
        self.assertNotIn("+873.1", tex)

        w34_p = json.loads((res / "wave34_pinns_aid_scpa_5seed_verified.json").read_text())
        scpa_e118 = w34_p["pinns_4site_loso"]["strata"]["explicit_phys_emergence_118"]["models_group_equal"]["AID_SCPA_Full_OOFRegime"]
        self.assertIn(f"{scpa_e118['ade1_full_m']:.4f} / {scpa_e118['fde1_full_m']:.4f}", tex)

        with tempfile.TemporaryDirectory() as td:
            out_zip = build_overleaf_zip(Path(td) / "overleaf.zip")
            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("main.tex", names)
                self.assertIn("references.bib", names)
                self.assertEqual(len([n for n in names if n.startswith("figures/")]), 9)
                self.assertIn("figures/fig23_wave26_31_ray_cpa_and_deocclusion.png", names)
                self.assertIn("figures/fig24_wave40_41_single_version_and_preonset.png", names)
                self.assertIn("figures/fig25_wave42_tnt_bodyparts_multianchor_kooij.png", names)

        w40 = json.loads((res / "wave40_single_version_master_and_cv_selector_5seed_verified.json").read_text())
        w41 = json.loads((res / "wave41_eb_consensus_and_dual_cv_5seed_verified.json").read_text())
        w42 = json.loads((res / "wave42_tnt_bodyparts_and_kooij_5seed_verified.json").read_text())
        p_top1 = w40["pinns_4site_loso_single_version_and_selector"]["strata"]["all_1482"]["models_group_equal"]["Primary_Top1_CondMedoid"]
        eb_all = w41["pinns_4site_loso_eb_shrinkage"]["all_1482"]["models_group_equal"]["EB_DualCV_Top1"]
        up_all = w42["pinns_4site_loso"]["all_1482"]["models"]["SameWeight_UpperHeadShoulder_Top1"]["site_equal"]
        tr_up = w42["pinns_4site_loso"]["all_1482"]["models"]["Train_UpperHeadShoulder_Slot0"]["site_equal"]
        self.assertIn(f"{p_top1['ade1_full_m']:.4f} / {p_top1['fde1_full_m']:.4f}", tex)
        self.assertIn(f"{eb_all['ade1_full_m']:.4f} / {eb_all['fde1_full_m']:.4f}", tex)
        self.assertIn(f"{up_all['ade1_full_m']:.4f}", tex)
        self.assertIn(f"{tr_up['ade1_full_m']:.4f} / {tr_up['fde1_full_m']:.4f}", tex)

    def test_ieee_abstract_word_count_and_no_codenames(self) -> None:
        root = Path(__file__).resolve().parents[1]
        tex = (root / "paper/ieee_tits_latex/main.tex").read_text(encoding="utf-8")
        md = (root / "paper/IEEE_TITS_ShortPose_Manuscript.md").read_text(encoding="utf-8")

        m_tex = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
        self.assertIsNotNone(m_tex)
        ab_tex = m_tex.group(1).strip()

        m_md = re.search(r"## Abstract\s+(.*?)\s+\*\*Index Terms\*\*", md, re.S)
        self.assertIsNotNone(m_md)
        ab_md = m_md.group(1).strip()

        for label, ab in (("latex", ab_tex), ("markdown", ab_md)):
            words = ab.split()
            self.assertGreaterEqual(len(words), 150, f"{label} abstract too short: {len(words)}")
            self.assertLessEqual(len(words), 250, f"{label} abstract exceeds 250 IEEE word limit: {len(words)}")
            for banned in ("Wave", "O2-M", "UD-SCPA", "AID-SCPA", "PCR6", "CondMedoid", "RKR6", "TMR6"):
                self.assertNotIn(banned, ab, f"Internal codename/wave {banned!r} found in {label} abstract")
            for req in ("56.89", "52.94", "0.92", "0.76", "6/10", "5/12", "3/10", "0.25"):
                self.assertIn(req, ab, f"Missing core result/boundary {req!r} in {label} abstract")

        self.assertIn("riaz2025pedgt", tex)
        self.assertIn("10.1109/IV64158.2025.11097602", md)


if __name__ == "__main__":
    unittest.main()
