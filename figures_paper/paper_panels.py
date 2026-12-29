"""Single source of truth for the paper figures: which panel file carries which letter on which page.

The letters and the row order follow the assembled figures (figures_paper/Haruka_Fig1-6.pdf).
  - paperstyle.save() gives every standalone panel the letter listed here (a panel that is not listed gets none);
  - compose_svg_pages.py tiles the rows below into one page per figure (vector SVG + PNG preview);
  - notebooks/build_notebooks.py prints the letter -> script -> file table of each notebook from it.
File stems keep their historical names (the folder fig2/ holds Fig. 1, fig3/ holds Fig. 2, and e.g. kr_e_* is
Fig. 6c), so the letter in a file name is not the letter in the paper: read it from this table.

A row entry is (stem, letters, script). letters: 'uv' = one file with two lettered axes (u, then v).
Fig. 1a,b (model schematic) is drawn by hand and has no script.
"""
_F1 = 'fig2/make_fig2.py'
_BL, _PL, _MK = 'fig3/make_fig3_haruka_blocks.py', 'fig3/make_fig3_plaque.py', 'fig3/make_fig3_markers.py'
_EB, _EC, _EI = 'exercise/make_exercise_blocks.py', 'exercise/make_exercise_clock_shift.py', 'exercise/make_intra_panel.py'
_PT, _FB = 'petracer/make_petracer_figure.py', 'fibrosis/make_fibrosis_figure.py'
_KR, _KZ = 'kras/make_kras_figure.py', 'kras/make_kras_zpc_scatter.py'


def _row(script, *panels):
    return [(stem, letters, script) for stem, letters in panels]


FIGS = {
    'Fig1_benchmark': dict(dir='fig2', title='Fig. 1c-g', rows=[
        # one drawing with five lettered axes; make_fig2.py also writes each of them as its own file (fig2a_* ... fig2e_*)
        _row(_F1, ('fig2_composite', 'cdefg')),
    ]),
    'Fig2_AD_plaque': dict(dir='fig3', title='Fig. 2', rows=[
        _row(_BL, ('fig3_starmap_m1_tissue_celltype', 'a'), ('fig3_starmap_m2_tissue_z_score', 'b'), ('fig3_starmap_m3_tissue_s_score', 'c'))
        + _row(_PL, ('fig3b_starmap_radial_profile', 'd')),
        _row(_BL, ('fig3_starmap_u1_z_umap_celltype', 'e'), ('fig3_starmap_u2_s_umap_celltype', 'f'),
             ('fig3_starmap_u3_z_umap_distance', 'g'), ('fig3_starmap_u4_s_umap_distance', 'h')),
        _row(_BL, ('fig3_codex_m1_tissue_celltype', 'i'), ('fig3_codex_m2_tissue_z_score', 'j'), ('fig3_codex_m3_tissue_s_score', 'k'))
        + _row(_PL, ('fig3a_codex_radial_profile', 'l')),
        _row(_BL, ('fig3_codex_u1_z_umap_celltype', 'm'), ('fig3_codex_u2_s_umap_celltype', 'n'),
             ('fig3_codex_u3_z_umap_distance', 'o'), ('fig3_codex_u4_s_umap_distance', 'p')),
        _row(_MK, ('fig3q_cross_species_microglia', 'q')) + _row(_PL, ('fig3c_codex_real_vs_shifted', 'r'), ('fig3d_starmap_real_vs_shifted', 's')),
        _row(_MK, ('fig3s_programmes_z_vs_s', 't')) + _row(_PL, ('fig3g_s_beyond_z', 'uv')),
    ]),
    'Fig2_ED_AD_plaque': dict(dir='fig3', title='Extended Data for Fig. 2 (microglia states, robustness)', rows=[
        _row(_MK, ('fig3t_starmap_s_umap_markers', 'a')),
        _row(_MK, ('fig3t_codex_s_umap_markers', 'b')),
        _row(_MK, ('fig3r_marker_heatmap', 'c')) + _row(_PL, ('fig3e_seed_robustness', 'd'), ('fig3f_arm_swap', 'e')),
    ]),
    'Fig3_exercise': dict(dir='exercise', title='Fig. 3', rows=[
        _row(_EB, ('exb_i_tissue_celltype', 'a')) + _row(_EC, ('ex_d_pred_vs_obs', 'b')),
        _row(_EB, ('exb_a_z_umap_celltype', 'c'), ('exb_b_s_umap_celltype', 'd'), ('exb_c_z_umap_region', 'e'), ('exb_d_s_umap_region', 'f')),
        _row(_EC, ('ex_a_observed', 'g'), ('ex_b_from_z', 'h'), ('ex_c_from_s', 'i')),
        _row(_EB, ('exb_e_z_umap_vascular_clock', 'j'), ('exb_f_s_umap_vascular_clock', 'k')) + _row(_EI, ('exb_m_intra_vascular_partition', 'l')),
    ]),
    'Fig4_PEtracer': dict(dir='petracer', title='Fig. 4', rows=[
        _row(_PT, ('pt_a_z_umap_celltype', 'a'), ('pt_b_s_umap_celltype', 'b'), ('pt_c_z_umap_clone', 'c'), ('pt_d_s_umap_clone', 'd')),
        _row(_PT, ('pt_e_tissue_celltype', 'e'), ('pt_f_tissue_clone', 'f'), ('pt_g_tissue_clone', 'g'), ('pt_h_tissue_clone', 'h')),
        _row(_PT, ('pt_i_niche_Malignant', 'i'), ('pt_j_niche_Malignant', 'j'), ('pt_k_niche_Malignant', 'k'),
             ('pt_l_niche_ARG1_macrophage', 'l'), ('pt_m_niche_ARG1_macrophage', 'm'), ('pt_n_niche_ARG1_macrophage', 'n')),
        _row(_PT, ('pt_o_results', 'o')),
    ]),
    'Fig5_lung_fibrosis': dict(dir='fibrosis', title='Fig. 5', rows=[
        _row(_FB, ('fib_a_tissue_he', 'a'), ('fib_b_tissue_lineage', 'b'), ('fib_c_tissue_afb_s', 'c'), ('fib_d_tissue_afb_z', 'd')),
        _row(_FB, ('fib_m_umap_z_lineage', 'e'), ('fib_n_umap_s_lineage', 'f'), ('fib_o_umap_z_region', 'g'), ('fib_p_umap_s_region', 'h')),
        _row(_FB, ('fib_e_region_pairs', 'i'), ('fib_f_niche_alignment', 'j'), ('fib_g_distance_supervised', 'k')),
        _row(_FB, ('fib_j_robustness', 'l'), ('fib_k_genes', 'm'), ('fib_l_shift', 'n')),
    ]),
    'Fig6_KRAS_inhibitor': dict(dir='kras', title='Fig. 6', rows=[
        _row(_KR, ('kr_a_tissue_tumour', 'a'), ('kr_b_tissue_mpas', 'b'), ('kr_e_umap_z_type', 'c'), ('kr_g_umap_z_mpas', 'd')),
        _row(_KR, ('kr_c_composition', 'g'), ('kr_d_subtype_response', 'h'), ('kr_f_umap_s_type', 'e'), ('kr_h_umap_s_mpas', 'f')),
        _row(_KR, ('kr_i_te_axis', 'i'), ('kr_j_tissue_nodule_te', 'j'), ('kr_k_te_vs_response', 'k')),
        _row(_KZ, ('kr_ed_zpc1_zpc2_te', 'l')) + _row(_KR, ('kr_n_zpc2_neighbours', 'm'), ('kr_s_nhood_enrichment', 'n')),
        _row(_KR, ('kr_u_example_hi', 'o'), ('kr_v_example_lo', 'p'), ('kr_t_liana', 'q')),
    ]),
}

LETTERS = {stem: letters for f in FIGS.values() for row in f['rows'] for stem, letters, _ in row}


def letters(stem: str) -> str:
    """Paper letter(s) of a panel file stem ('' if the panel is not in a paper figure)."""
    return LETTERS.get(stem, '')


def table(fig: str) -> list[tuple[str, str, str]]:
    """(letter, script, panel file) rows of one figure, in letter order, for the notebooks."""
    f = FIGS[fig]; out, last = [], None
    for row in f['rows']:
        for stem, let, script in row:
            if let: last = [let if len(let) == 1 else f'{let[0]}-{let[-1]}', script, [stem]]; out.append(last)
            else: last[2].append(stem)
    out.sort(key=lambda r: r[0])
    return [(l, f'figures_paper/{s}', ', '.join(f'{f["dir"]}/{x}.svg' for x in st)) for l, s, st in out]
