function model = hc_train(pairs, scale, opts)
%HC_TRAIN Train the HDP-CPP model: filter (intra-scale HDP-CPP) and inter-scale operators.
%   pairs: {X, Y; ...}.  opts.filter (hc_learn_filter options), opts.interscale (hc_interscale_config),
%   opts.details (default true).
if nargin < 3, opts = struct(); end
if ~isfield(opts, 'filter'), opts.filter = struct(); end
if ~isfield(opts, 'interscale'), opts.interscale = hc_interscale_config(); end
if ~isfield(opts, 'details'), opts.details = true; end
spec = hc_filter_spec(scale);
fl = hc_learn_filter(pairs, spec, opts.filter);
model = struct('scale', scale, 'M', spec.M, 'c', fl.c, 'post_sigma', 0, 'self_validation', 1);
model.spec = spec;
model.h = hc_half_to_full(spec, fl.c);
model.bank = hc_modulated_bank(model.h, scale);
model.has_details = opts.details;
if opts.details
    ism = hc_train_interscale(pairs, model.h, model.bank, scale, opts.interscale);
    fn = fieldnames(ism);
    for i = 1:numel(fn), model.(fn{i}) = ism.(fn{i}); end
    model = hc_calibrate(model, pairs);
end
model.filter_learning = fl;
end
