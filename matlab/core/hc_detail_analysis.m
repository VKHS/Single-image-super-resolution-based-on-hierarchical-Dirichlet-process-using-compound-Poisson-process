function T = hc_detail_analysis(R, bank, scale)
%HC_DETAIL_ANALYSIS Detail bands of an image (cell over hc_detail_keys rows).
B = hc_dwt2(R, bank, scale);
keys = hc_detail_keys(scale);
T = cell(size(keys, 1), 1);
for q = 1:size(keys, 1)
    T{q} = B{keys(q, 1), keys(q, 2)};
end
end
