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
