function [Y, rho] = hc_upscale(model, X, opts)
%HC_UPSCALE HR estimate of the LR image X (float, not rounded), see model.py.
%   opts.details (default true), opts.post_sigma (default model.post_sigma),
%   opts.noise_a / opts.noise_sigma_r (compound-Poisson denoising, default off),
%   opts.noise_law (law of hc_compound_noise: matched transform) or opts.noise = 'auto' (hc_estimate_noise),
%   opts.gains = 'two-scales' (default, the method), 'three-scales' or 'calibrated', see hc_validated_gains.
if nargin < 3, opts = struct(); end
if ~isfield(opts, 'details'), opts.details = true; end
if ~isfield(opts, 'post_sigma'), opts.post_sigma = double(model.post_sigma); end
s = model.scale;
X = double(X);
[R0, C0] = size(X);
if isfield(opts, 'noise') && ischar(opts.noise) && strcmp(opts.noise, 'auto')
    e = hc_estimate_noise(X);
    if e.a > 0 || e.sigma_r > 0                          % otherwise no noise was found, and the image stays as it is
        if e.a <= 0, e.a = 1e-3 * max(e.sigma_r, 1e-3); end
        X = hc_denoise(X, model.bank, s, e.a, e.sigma_r);
    end
elseif isfield(opts, 'noise_law')
    X = hc_denoise(X, model.bank, s, opts.noise_law);
elseif isfield(opts, 'noise_a') && opts.noise_a > 0
    sr = 0; if isfield(opts, 'noise_sigma_r'), sr = opts.noise_sigma_r; end
    X = hc_denoise(X, model.bank, s, opts.noise_a, sr);
end
pr = mod(-R0, s); pc = mod(-C0, s);
Xp = X([1:R0, R0:-1:R0 - pr + 1], [1:C0, C0:-1:C0 - pc + 1]);
Y = hc_wzp(Xp, model.h, s);
rho = [];
if opts.details && model.has_details
    det = hc_interscale_predict(model, Xp);
    nk = numel(det);
    rho = ones(nk, 1);
    if double(model.self_validation)
        gains = 'two-scales'; if isfield(opts, 'gains'), gains = opts.gains; end
        rho = hc_validated_gains(model, Xp, gains);
    end
    for q = 1:nk
        det{q} = rho(q) * det{q};
    end
    Y = Y + hc_detail_synthesis(det, model.bank, s, size(Y));
end
Y = Y(1:s * R0, 1:s * C0);
Y = hc_post_filter(Y, opts.post_sigma);
end
