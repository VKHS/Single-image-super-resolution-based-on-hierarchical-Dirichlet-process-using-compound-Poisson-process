function smoke_test()
%SMOKE_TEST Train a tiny model in MATLAB/Octave and up-scale with it; check the samplers.
rand('seed', 1); randn('seed', 1); %#ok<RAND>
here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
imgs = {'camera', 'astronaut', 'coffee', 'rocket'};
pairs = cell(numel(imgs), 2);
for i = 1:numel(imgs)
    Y = double(imread(fullfile(root, 'data', 'test_images', [imgs{i} '.png'])));
    r0 = floor((size(Y, 1) - 96) / 2); c0 = floor((size(Y, 2) - 96) / 2);
    Y = Y(r0 + (1:96), c0 + (1:96));
    pairs{i, 2} = Y;
    pairs{i, 1} = hc_degrade(Y, 2, 'ideal');
end
fprintf('smoke test\n');
% ---- brute-force check of the explicit-duration messages (T = 4, K = 3)
st = hc_hdpcpp_state(hc_hdpcpp_config('K', 3));
st.pi0 = [0.2 0.5 0.3]; st.pibar = [0.3 0.3 0.4; 0.1 0.6 0.3; 0.5 0.25 0.25]; st.lam = [0.7 1.9 3.1];
ell = [-0.3 0.2 -1; 0.4 -0.6 0.1; -0.2 0.3 0.5; 1 -1 0.2];
[~, logp, logS, Bstar] = hc_hdpcpp_backward(st, ell);
total = log(sum(st.pi0 .* exp(Bstar(1, :))));
Pi = hc_hdpcpp_transitions(st);
acc = 0;
for z1 = 1:3, for z2 = 1:3, for z3 = 1:3, for z4 = 1:3 %#ok<ALIGN>
    z = [z1 z2 z3 z4];
    starts = [1, find(diff(z) ~= 0) + 1]; lens = diff([starts, 5]); s = z(starts);
    lp = log(st.pi0(s(1)));
    for q = 1:numel(s)
        if q == numel(s), lp = lp + logS(lens(q) + 1, s(q)); else, lp = lp + logp(lens(q) + 1, s(q)) + log(Pi(s(q), s(q + 1))); end
    end
    acc = acc + exp(lp + sum(ell(sub2ind(size(ell), 1:4, z))));
end, end, end, end
hc_assert_close('messages = sum over all 81 segmentations', total, log(acc), 1e-10);
% ---- the sampler against the posterior by enumeration (docs/11, Theorem 10; golden_exact_posterior.mat)
G = load(fullfile(here, 'golden', 'golden_exact_posterior.mat'));
st = hc_hdpcpp_state(hc_hdpcpp_config('K', 3, 'm0', 0, 'k0', 0.2, 'a0', 2.5, 'b0', 0.2));
ns = hc_node_stats(G.y); st = hc_hdpcpp_init(st, ns, ones(1, 7));
nb = 20; nsw = 150; b = zeros(nb, 7);
for q = 1:nb
    for it = 1:nsw
        [st, segs] = hc_hdpcpp_sweep(st, ns);
        b(q, segs(2:end, 1)) = b(q, segs(2:end, 1)) + 1 / nsw;
    end
end
b = b(3:end, :); se = std(b, 0, 1) / sqrt(size(b, 1));
fprintf('  boundary probabilities: sampler %s\n                          exact   %s\n', mat2str(mean(b, 1), 2), mat2str(G.boundary, 2));
assert(all(abs(mean(b, 1) - G.boundary) < 5 * se + 0.01), 'the sampler must reproduce the exact posterior');
% ---- a state with a tiny weight can have 1e14 customers: their tables must not take 1e14 steps
m = zeros(1, 400); t0 = tic;
for q = 1:400, m(q) = hc_crt(1e14, 0.5); end
e = 0.5 * (log(1e14) - psi(0.5));
fprintf('  tables of 1e14 customers: %.2f, expected %.2f (%.1f s)\n', mean(m), e, toc(t0));
assert(abs(mean(m) - e) < 5 * std(m) / sqrt(400), 'number of tables of a huge count');
% ---- an image without an edge says nothing about the filter: infinite variance, weight 0 (docs/11, Theorem 15)
spec = hc_filter_spec(2); c0 = hc_daub8_start(spec); fX = 90 * ones(16); fY = 90 * ones(32);
[c, ~, cov] = hc_lm_fit(fX, fY, spec, c0, 3);
assert(all(isinf(diag(cov))) && max(abs(c(:) - c0(:))) < 1e-9, 'flat image, image-domain fit');
[c, ~, cov] = hc_ls_filter(hc_pair_statistics(fX, fY, spec), spec, c0);
assert(all(isinf(diag(cov))) && max(abs(c(:) - c0(:))) < 1e-9, 'flat image, statistics');
ns = hc_node_stats([1 2; 3 4], [1 0; 1 1]);
assert(isequal(ns.n, [2 1]) && isequal(ns.slogw, [0 0]) && isequal(ns.swy, [4 4]), 'missing observations');
fprintf('  an image without an edge has no weight\n');
% ---- an image without noise: the estimate is exactly zero
e = hc_estimate_noise(kron(200 * rand(16), ones(16)));
assert(e.a == 0 && e.sigma2 == 0, 'an image without noise');
% ---- tiny training run
opts.filter = struct('sweeps_per_pair', 150);
opts.interscale = hc_interscale_config('K', 6, 'n_per_relation', 2000, 'sweeps', 8, 'burn_in', 4, 'keep', 2);
t0 = tic;
model = hc_train(pairs, 2, opts);
fprintf('  trained in %.1f s, learned amplitudes %s\n', toc(t0), mat2str(model.spec.D * model.c / sqrt(2), 4));
Y = double(imread(fullfile(root, 'data', 'test_images', 'chelsea.png')));
[X, Y] = hc_lr_hr(Y(1:120, 1:160), 2, 'ideal');
out = hc_quantize(hc_upscale(model, X));
ll = hc_quantize(hc_upscale(model, X, struct('details', false)));
bic = hc_quantize(hc_imresize(X, 2));
fprintf('  chelsea crop x2: bicubic %.3f dB, LL path %.3f dB, full %.3f dB\n', ...
        hc_psnr(Y, bic, 2), hc_psnr(Y, ll, 2), hc_psnr(Y, out, 2));
assert(isequal(size(out), size(Y)), 'output size');
h0 = hc_half_to_full(model.spec, hc_daub8_start(model.spec));
p0 = 0; p1 = 0;
for i = 1:size(pairs, 1)
    p0 = p0 + hc_psnr(pairs{i, 2}, hc_wzp(pairs{i, 1}, h0, 2)) / size(pairs, 1);
    p1 = p1 + hc_psnr(pairs{i, 2}, hc_wzp(pairs{i, 1}, model.h, 2)) / size(pairs, 1);
end
fprintf('  training pairs: Daub-8 start %.3f dB, learned filter %.3f dB\n', p0, p1);
assert(p1 > p0 + 0.05, 'the learned filter must improve on the Daub-8 start');
% ---- denoising
Xn = 1.0 * poissrnd_base(X);
Xd = hc_denoise(Xn, model.bank, 2, 1.0);
fprintf('  Poisson noise on the LR image: %.2f dB -> %.2f dB after denoising\n', hc_psnr(X, Xn), hc_psnr(X, Xd));
assert(hc_psnr(X, Xd) > hc_psnr(X, Xn) + 1, 'denoising must help');
fprintf('smoke test: passed\n');
end

function y = poissrnd_base(x)
y = zeros(size(x));
for i = 1:numel(x), y(i) = hc_rand_poisson(x(i)); end
end
