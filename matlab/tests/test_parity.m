function test_parity()
%TEST_PARITY Every deterministic stage against the Python golden vectors (matlab/tests/golden).
here = fileparts(mfilename('fullpath'));
gd = fullfile(here, 'golden');
fprintf('parity with Python\n');
% ---- filters
G = load(fullfile(gd, 'golden_filters.mat'));
for s = [2 3]
    spec = hc_filter_spec(s);
    c = hc_daub8_start(spec);
    hc_assert_close(sprintf('design matrix x%d', s), spec.D, G.(sprintf('D%d', s)), 1e-12);
    hc_assert_close(sprintf('Daub-8 start x%d', s), c(:)', G.(sprintf('start%d', s)), 1e-12);
    hc_assert_close(sprintf('symmetric filter x%d', s), hc_half_to_full(spec, c), G.(sprintf('h%d', s)), 1e-12);
    z = hc_two_state_seed(spec);
    hc_assert_close(sprintf('two-state seed x%d', s), z(:)', G.(sprintf('seed%d', s)), 0);
    hc_assert_close(sprintf('free bins x%d', s), spec.free, G.(sprintf('free%d', s)), 0);
    bank = hc_modulated_bank(hc_half_to_full(spec, c), s);
    hc_assert_close(sprintf('modulated bank x%d', s), cat(1, bank{:}), G.(sprintf('bank%d', s)), 1e-12);
end
% ---- dwt, wzp, least-squares targets
G = load(fullfile(gd, 'golden_dwt.mat'));
for s = [2 3]
    spec = hc_filter_spec(s);
    h = hc_half_to_full(spec, hc_daub8_start(spec));
    bank = hc_modulated_bank(h, s);
    X = G.(sprintf('X%d', s));
    B = hc_dwt2(X, bank, s);
    ref = G.(sprintf('bands%d', s));
    q = 0;
    for i = 1:s
        for j = 1:s
            q = q + 1;
            hc_assert_close(sprintf('dwt2 x%d band (%d,%d)', s, i - 1, j - 1), B{i, j}, squeeze(ref(q, :, :)), 1e-9);
        end
    end
    hc_assert_close(sprintf('wavelet zero padding x%d', s), hc_wzp(X, h, s), G.(sprintf('wzp%d', s)), 1e-9);
    T = hc_fit_detail_targets(G.(sprintf('R%d', s)), bank, s, 20);
    ref = G.(sprintf('T%d', s));
    for q = 1:numel(T)
        hc_assert_close(sprintf('least-squares targets x%d band %d', s, q), T{q}, squeeze(ref(q, :, :)), 1e-6);
    end
end
% ---- degradations and metrics
G = load(fullfile(gd, 'golden_degradation.mat'));
hc_assert_close('ideal degradation x2', hc_ideal_degrade(G.Y, 2), G.ideal2, 1e-9);
hc_assert_close('ideal degradation x3', hc_ideal_degrade(G.Y, 3), G.ideal3, 1e-9);
hc_assert_close('bicubic degradation x2', hc_imresize(G.Y, 1 / 2), G.bicubic2, 1e-9);
hc_assert_close('bicubic degradation x3', hc_imresize(G.Y, 1 / 3), G.bicubic3, 1e-9);
hc_assert_close('ideal up-sampling x2', hc_ideal_upsample(hc_ideal_degrade(G.Y, 2), 2), G.up2, 1e-8);
hc_assert_close('imresize bicubic x2', hc_imresize(G.Y(1:20, 1:30), 2, 'bicubic'), G.resize_bicubic, 1e-9);
hc_assert_close('imresize lanczos3 x2', hc_imresize(G.Y(1:20, 1:30), 2, 'lanczos3'), G.resize_lanczos3, 1e-9);
hc_assert_close('PSNR', hc_psnr(G.Y, G.Z, 2), G.psnr, 1e-9);
hc_assert_close('SSIM', hc_ssim(G.Y, G.Z, 2), G.ssim, 1e-9);
hc_assert_close('patches', hc_patches(G.Y(1:9, 1:11), 5), G.patches, 1e-9);
% ---- HDP-CPP messages
for dur = {'poisson', 'geometric', 'negbin'}
    G = load(fullfile(gd, ['golden_hdpcpp_' dur{1} '.mat']));
    st = hc_hdpcpp_state(hc_hdpcpp_config('K', 4, 'duration', dur{1}));
    st.pi0 = G.pi0; st.pibar = G.pibar; st.lam = G.lam;
    if isfield(G, 'r'), st.r = G.r; end
    [~, logp, logS, Bstar, B] = hc_hdpcpp_backward(st, G.ell);
    fin = isfinite(G.logp);
    hc_assert_close(['duration log-pmf (' dur{1} ')'], logp(fin), G.logp(fin), 1e-10);
    fin = isfinite(G.logS);
    hc_assert_close(['duration log-survival (' dur{1} ')'], logS(fin), G.logS(fin), 1e-10);
    hc_assert_close(['backward messages Bstar (' dur{1} ')'], Bstar, G.Bstar, 1e-9);
    hc_assert_close(['backward messages B (' dur{1} ')'], B, G.B, 1e-9);
end
% ---- Levenberg-Marquardt fit of one pair
G = load(fullfile(gd, 'golden_lm.mat'));
spec = hc_filter_spec(2);
[c, E] = hc_lm_fit(G.X, G.Y, spec, hc_daub8_start(spec), 6);
hc_assert_close('LM highest-PSNR filter', c(:)', G.c, 1e-7);
hc_assert_close('LM squared error (relative)', E / G.E, 1, 1e-9);
% ---- complete pipeline with the bundled models
files = dir(fullfile(gd, 'golden_pipeline_*.mat'));
root = fileparts(here);
for f = files'
    name = strrep(strrep(f.name, 'golden_pipeline_', ''), '.mat', '');
    G = load(fullfile(gd, f.name));
    model = hc_load_model(fullfile(fileparts(root), 'models', [name '.mat']));
    [Y, rho] = hc_upscale(model, G.X);
    det = hc_interscale_predict(model, G.X);
    for q = 1:numel(det)
        hc_assert_close(sprintf('%s level-0 band %d', name, q), det{q}, squeeze(G.det(q, :, :)), 1e-8);
    end
    hc_assert_close([name ' self-validation rho'], rho(:)', G.rho, 1e-7);
    hc_assert_close([name ' LL path'], hc_upscale(model, G.X, struct('details', false)), G.ll, 1e-8);
    hc_assert_close([name ' full HR output'], Y, G.full, 1e-6);
end
fprintf('parity: all passed\n');
end
