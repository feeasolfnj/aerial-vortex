function generate_model_vectors(model_dir, manifest_path, output_dir, count)
% Execute the original Aerial 5GModel functions, no CUDA or Vortex.
    pxsch = fullfile(model_dir, 'pxsch');
    shared = fullfile(model_dir, 'shared');
    addpath(pxsch, '-begin');
    addpath(shared, '-begin');
    names = {'add_CRC_LUT', 'code_block_segment', 'LDPC_encode', 'rate_match'};
    dirs = {shared, pxsch, pxsch, pxsch};
    for j = 1:numel(names)
        assert(strcmp(which(names{j}), fullfile(dirs{j}, [names{j} '.m'])));
    end
    meta = jsondecode(fileread(manifest_path));
    p = meta.profile;
    bg = load(fullfile(pxsch, sprintf('Tanner_BG%d.mat', p.BG)));
    crc = load(fullfile(pxsch, 'crcTable.mat'));
    prefix = sprintf('BG%d_', p.BG);
    table.([prefix 'NeighborIndicies']) = bg.NeighborIndicies;
    table.([prefix 'numNeighbors']) = bg.numNeighbors;
    for j = 1:8
        k = sprintf('NeighborPermutations_LS%d', j);
        table.([prefix k]) = bg.(k);
    end
    table.crcTable_24A = crc.crcTable_24A;
    table.crcTable_24B = crc.crcTable_24B;
    table.crcTable_16 = crc.crcTable_16;
    lifts = [2,3,5,7,9,11,13,15];
    idx = [];
    for j = 1:8
        if any(p.Z == lifts(j) * 2.^(0:7))
            idx = j;
        end
    end
    assert(~isempty(idx));
    if p.TBCRC == 16
        poly = '16';
    else
        poly = '24A';
    end
    mkdir(output_dir);
    rng(20261204 + p.RB*100 + p.MCS);
    payloads = uint8(floor(256*rand(p.A/8, count)));
    f1 = fopen(fullfile(output_dir,'payload.bin'),'wb');
    f2 = fopen(fullfile(output_dir,'code.bits'),'wb');
    f3 = fopen(fullfile(output_dir,'rate.bits'),'wb');
    assert(f1 >= 0 && f2 >= 0 && f3 >= 0);
    fwrite(f1, payloads, 'uint8');
    for t = 1:count
        raw = payloads(:,t);
        tb = zeros(p.A,1);
        for j=1:8
            tb(j:8:end) = bitget(raw,9-j);
        end
        tb_crc = add_CRC_LUT(tb, poly, table);
        cb = code_block_segment(tb_crc,p.CB,p.K,p.K-p.KP,p.KP,table);
        [encoded, clean] = LDPC_encode(cb,p.CB,p.K,p.K-p.KP,p.BG,idx,p.Z,table);
        final = rate_match(encoded,p.CB,p.QM,1,p.G/p.QM,0,p.BG,p.Z,0,p.G);
        assert(numel(clean) == p.CB*p.N*p.Z && numel(final) == p.G);
        assert(all(clean(:)==0 | clean(:)==1) && all(final(:)==0 | final(:)==1));
        fwrite(f2,uint8(clean(:)),'uint8');
        fwrite(f3,uint8(final(:)),'uint8');
    end
    fclose(f1); fclose(f2); fclose(f3);
    out=struct('profile',p,'count',count,'engine',version(),'generator','official Aerial 5GModel .m');
    fid=fopen(fullfile(output_dir,'meta.json'),'wt');
    fprintf(fid,'%s\n',jsonencode(out));fclose(fid);
    fprintf('MODEL_VECTORS rb=%d mcs=%d count=%d\n',p.RB,p.MCS,count);
end
