%DEMO_WALKTHROUGH The HDP-CPP method step by step on four small LR-HR pairs.
setup_paths;
rand('seed', 3); randn('seed', 3); %#ok<RAND>
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
names = {'camera', 'astronaut', 'coffee', 'rocket', 'coins'};
pairs = cell(numel(names), 2);
for i = 1:numel(names)
    Y = double(imread(fullfile(root, 'data', 'test_images', [names{i} '.png'])));
    Y = Y(1:128, 1:128);
    pairs{i, 2} = Y; pairs{i, 1} = hc_degrade(Y, 2, 'ideal');
end
spec = hc_filter_spec(2);
% 1. Daub-8 start and the two-state seed (Fig. 3c, N_BLUE(9, 8), N_RED(9, 21))
c0 = hc_daub8_start(spec);
a0 = spec.D * c0 / sqrt(2);
z0 = hc_two_state_seed(spec);
fprintf('1. Daub-8 start (normalised frequency-domain coefficients, bins 0..7):\n   %s\n', mat2str(a0', 4));
fprintf('   two-state seed (1 = blue, 2 = red): %s\n', mat2str(z0'));
% 2. highest-PSNR filter of the first pair (Levenberg-Marquardt)
[c1, ~, cov] = hc_lm_fit(pairs{1, 1}, pairs{1, 2}, spec, c0, 8);
fprintf('2. highest-PSNR coefficients of pair 1: %s\n   Laplace s.d.: %s\n', ...
        mat2str((spec.D * c1 / sqrt(2))', 4), mat2str(sqrt(diag(cov))', 2));
% 3. sequential HDP-CPP learning with the blocked Gibbs sampler
res = hc_learn_filter(pairs, spec, struct('sweeps_per_pair', 200));
fprintf('3. posterior coefficients after each pair:\n');
disp(res.posterior_amplitude);
fprintf('   CPP rates of the final state: %s\n', mat2str(res.state.lam, 3));
% 4. two-level decomposition of an LR image with the learned bank
h = hc_half_to_full(spec, res.c);
bank = hc_modulated_bank(h, 2);
X = pairs{3, 1};
B1 = hc_dwt2(X, bank, 2); B2 = hc_dwt2(B1{1, 1}, bank, 2);
fprintf('4. two-level decomposition: LL2 %s, level-1 bands %s, level-2 bands %s\n', ...
        mat2str(size(B2{1, 1})), mat2str(size(B1{2, 1})), mat2str(size(B2{2, 1})));
% 5. up-scaling with the bundled model (inter-scale operators and self-validation)
model = hc_load_model(fullfile(root, 'models', 'hdpcpp_ideal_x2.mat'));
[Yh, rho] = hc_upscale(model, X);
fprintf('5. bundled model on pair 3: PSNR %.3f dB (bicubic %.3f dB), rho = %s\n', ...
        hc_psnr(pairs{3, 2}, hc_quantize(Yh), 2), hc_psnr(pairs{3, 2}, hc_quantize(hc_imresize(X, 2)), 2), mat2str(rho', 3));
