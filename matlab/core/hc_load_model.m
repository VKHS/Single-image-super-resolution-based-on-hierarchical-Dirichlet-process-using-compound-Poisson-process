function model = hc_load_model(path)
%HC_LOAD_MODEL Load a model exported by python/scripts/export_models.py (.mat).
%   Fields: scale, M, c (half filter), h, post_sigma, self_validation and the
%   inter-scale posterior samples is_pi0 (S x K), is_m / is_v (S x K x d),
%   is_B (S x K x p x nb), is_s2, standardisation is_f_mean, is_f_std, is_x_scale, is_w_scale.
model = load(path);
model.scale = double(model.scale);
model.spec = hc_filter_spec(model.scale, double(model.M));
model.c = model.c(:);
model.h = hc_half_to_full(model.spec, model.c);
model.bank = hc_modulated_bank(model.h, model.scale);
model.has_details = isfield(model, 'is_pi0');
end
