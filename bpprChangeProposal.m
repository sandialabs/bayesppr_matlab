classdef bpprChangeProposal
    % Structure to store data

    properties
        n_ridge
        n_act
        feat
        n_quant
        proj_dir
        proj
        ridge_type
        knots
        ridge_basis
        n_basis
        BtB
        Bty
        idx_ridge
        basis_idx
        qf_info
        log_mh
        log_mh_bd
        sse
        w_feat
        wfeat_norm
        valid
    end

    methods
        function obj = bpprChangeProposal(state, data, prior, specs, local)
            % local = true: keep the direction and move the first knot by
            % a uniform step of at most specs.local_width times the width of
            % its prior range, rejecting steps that leave the range.  The
            % step is symmetric and the knot's prior is uniform on that
            % range, so the acceptance ratio is the likelihood ratio, as
            % for the ordinary change move.
            if nargin < 5, local = false; end
            obj.valid = true;
            % Draw one of the quantitative ridge functions. Indexing explicitly
            % rather than calling randsample on the vector, because randsample
            % treats a one-element vector as a population size.
            obj.idx_ridge = state.idx_ridge_quant(randi(numel(state.idx_ridge_quant)));

            obj.n_act = state.n_act(obj.idx_ridge);
            obj.feat = state.feat(obj.idx_ridge, 1:obj.n_act);
            proj_dir_curr = state.proj_dir(obj.idx_ridge,1:obj.n_act);

            if local
                if state.ridge_type(obj.idx_ridge) ~= "cont"
                    obj.valid = false;    % nothing to move
                    return;
                end
                obj.proj_dir = proj_dir_curr(:);
            elseif state.n_act(obj.idx_ridge) == 1
                obj.proj_dir = randsample([-1, 1], 1);
            else
                obj.proj_dir = rps(proj_dir_curr, specs.proj_dir_prop_prec);
            end

            obj.proj = data.X_st(:,obj.feat) * obj.proj_dir;  % get proposed projections

            if state.ridge_type(obj.idx_ridge) == "cont"  % Are any features continuous for this ridge function?
                max_knot0 = quantile(obj.proj, prior.p_dat_max);
                rg_knot0 = (max_knot0 - min(obj.proj))./prior.prob_relu;
                if local
                    knot0 = state.knots(obj.idx_ridge, 1) + specs.local_width * rg_knot0 * (2 * rand(1) - 1);
                    if knot0 > max_knot0 || knot0 < max_knot0 - rg_knot0
                        obj.valid = false;
                        return;
                    end
                else
                    knot0 = max_knot0 - rg_knot0 * rand(1);
                end
                obj.knots = [knot0, quantile(obj.proj(obj.proj > knot0), prior.knot_quants)];
                if length(unique(obj.knots)) < length(obj.knots)  % duplicates
                    obj.ridge_basis = nan;
                    obj.valid = false;
                    return;
                end

                obj.ridge_basis = get_mns_basis(obj.proj, obj.knots);
            else
                obj.knots = nan;
                obj.ridge_basis = obj.proj;
            end

            if prior.center_basis
                obj.ridge_basis = obj.ridge_basis - mean(obj.ridge_basis, 1);
            end

            % inner product of proposed new basis functions
            PtP = obj.ridge_basis' * obj.ridge_basis;
            BtP = state.basis_mat' * obj.ridge_basis;
            Pty = obj.ridge_basis' * data.y;

            obj.BtB = state.BtB(1:state.n_basis_total, 1:state.n_basis_total);
            obj.BtB(state.basis_idx{obj.idx_ridge+1},:) = BtP';
            obj.BtB(:, state.basis_idx{obj.idx_ridge+1}) = BtP;
            obj.BtB(state.basis_idx{obj.idx_ridge+1}, state.basis_idx{obj.idx_ridge+1}) = PtP;

            obj.Bty = state.Bty(1:state.n_basis_total);
            obj.Bty(state.basis_idx{obj.idx_ridge+1}) = Pty;
        end

        function obj = get_log_mh(obj, state, data, prior)
            obj.qf_info = qf_info(obj.BtB, obj.Bty, prior.intercept);
            obj.log_mh = nan;
            if ~isnan(obj.qf_info.qf)
                if obj.qf_info.qf < data.ssy
                    obj.sse = get_sse(data.ssy, state.c_var_coefs, obj.qf_info.qf);
                    % compute the acceptance probability
                    obj.log_mh = prior.log_lik_sse(obj.sse, data.n) - prior.log_lik_sse(state.sse, data.n);
                end
            end
        end

    end
end
