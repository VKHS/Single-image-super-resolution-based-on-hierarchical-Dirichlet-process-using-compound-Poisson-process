function model = hc_calibrate(model, pairs)
%HC_CALIBRATE Factor of the detail gains that minimises the squared error on LR-HR pairs (docs/11, Theorem 19 e).
%   pairs: {X, Y; ...} as in hc_train.  Sets model.gain_factor, used by hc_upscale(model, X, struct('gains', 'calibrated')).
s = model.scale;
num = 0; den = 0;
for j = 1:size(pairs, 1)
    X = double(pairs{j, 1}); Y = double(pairs{j, 2});
    r = floor(size(X) / s) * s;
    X = X(1:r(1), 1:r(2)); Y = Y(1:s * r(1), 1:s * r(2));
    rho = hc_validated_gains(model, X);
    P = hc_interscale_predict(model, X);
    T = hc_fit_detail_targets(Y - hc_wzp(X, model.h, s), model.bank, s, 20);
    for k = 1:numel(P)
        num = num + rho(k) * sum(P{k}(:) .* T{k}(:));
        den = den + rho(k) ^ 2 * sum(P{k}(:) .^ 2);
    end
end
if den > 0, model.gain_factor = num / den; else, model.gain_factor = 1; end
end
