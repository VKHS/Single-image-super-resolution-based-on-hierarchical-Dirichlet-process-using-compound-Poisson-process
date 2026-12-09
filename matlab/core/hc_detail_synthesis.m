function R = hc_detail_synthesis(T, bank, scale, shape)
%HC_DETAIL_SYNTHESIS Synthesis of the detail bands T (cell over hc_detail_keys rows), LL = 0.
keys = hc_detail_keys(scale);
B = cell(scale, scale);
for q = 1:size(keys, 1)
    B{keys(q, 1), keys(q, 2)} = T{q};
end
R = hc_idwt2(B, bank, scale, shape);
end
