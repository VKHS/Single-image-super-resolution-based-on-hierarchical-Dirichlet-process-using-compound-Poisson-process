function [Z, W] = hc_relation_data(F, C, h, bank, s, P, cg_iters)
%HC_RELATION_DATA Patches of the coarse image C and least-squares detail targets of F - WZP_s(C).
T = hc_fit_detail_targets(F - hc_wzp(C, h, s), bank, s, cg_iters);
Z = hc_patches(C, P);
W = zeros(size(Z, 1), numel(T));
for q = 1:numel(T)
    W(:, q) = reshape(T{q}', [], 1);
end
end
