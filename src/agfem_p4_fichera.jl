module agfem_fichera
using Gridap
using GridapEmbedded
using GridapDistributed
using GridapP4est
using MPI
using PartitionedArrays
using Gridap.Arrays, Gridap.FESpaces, Gridap.Fields, Gridap.Geometry, Gridap.TensorValues, Gridap.Adaptivity, Gridap.Algebra, Gridap.ReferenceFEs, Gridap.CellData

include("auxiliary_functions.jl")

function expand_constraints(Σ1, M1, C1, Σ2, M2, C2)
    # Store new rows for Tables
    M_new_rows = Vector{Vector{Int}}(undef, length(Σ1))
    C_new_rows = Vector{Vector{Float64}}(undef, length(Σ1))
  
    # For each dof in Σ1
    for i in eachindex(Σ1)
      dofs_i = M1[i]
      coeffs_i = C1[i]
  
      # New lists for this row
      new_dofs = Int[]
      new_coeffs = Float64[]
      for (dof, coeff) in zip(dofs_i, coeffs_i)
        # println(dof)
        if dof in Σ2
          # Hanging — expand
          idx = findall(x->x in dof, Σ2) # find its index in Σ2
          for j in idx
            dofs_h = M2[j]
            coeffs_h = C2[j]
            for (dof_h, coeff_h) in zip(dofs_h, coeffs_h)
                push!(new_dofs, dof_h)
                push!(new_coeffs, coeff * coeff_h)
            end # for
          end # for  
        else
          # Regular — keep
          push!(new_dofs, dof)
          push!(new_coeffs, coeff)
        end
      end

      val_to_sum = Dict{Int, Float64}()

      for (x, y) in zip(new_dofs, new_coeffs)
        if haskey(val_to_sum, x)
          val_to_sum[x] += y
        else
          val_to_sum[x] = y
        end
      end
      
      # Extract result
      unique_dofs = collect(keys(val_to_sum))
      sums_coeffs = collect(values(val_to_sum))

      M_new_rows[i] = unique_dofs
      C_new_rows[i] = sums_coeffs
    end
  
    # Wrap new rows in Tables
    M_new = Gridap.Arrays.Table(M_new_rows)
    C_new = Gridap.Arrays.Table(C_new_rows)

    return M_new, C_new
end


"""
    DISTRIBUTED AGFEMFESPACE
"""

function AgFEMSpace(
    bgmodel::GridapDistributed.DistributedDiscreteModel,
    trian,
    f::GridapDistributed.DistributedFESpace,
    bgcell_to_bgcellin::AbstractArray{<:AbstractVector},sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs,
    g::GridapDistributed.DistributedFESpace=f
  )
    bgmodel_gids = get_cell_gids(bgmodel)
    spaces = map(
      local_views(f),
      bgcell_to_bgcellin,
      local_views(g),
      local_views(bgmodel_gids),
      local_views(sDOF_to_dof),
      local_views(sDOF_to_dofs),
      local_views(sDOF_to_coeffs)) do f,bgcell_to_bgcellin,g,gids,sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs
        println(sDOF_to_dof)
        AgFEMSpace(f,bgcell_to_bgcellin,sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,g,local_to_global(gids))
    end # map

    gids =  GridapDistributed.generate_cell_gids(trian)
    vector_type = GridapDistributed._find_vector_type(spaces,gids)
    GridapDistributed.DistributedSingleFieldFESpace(spaces,gids,trian,vector_type)
  end # function


  function AgFEMSpace(
    f::SingleFieldFESpace,
    bgcell_to_bgcellin::AbstractVector,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs,
    g::SingleFieldFESpace=f,
    args...)
  
    @assert get_triangulation(f) === get_triangulation(g)
    AgFEMSpace(f,bgcell_to_bgcellin,get_fe_basis(g),get_fe_dof_basis(g),sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs,args...)
  end

    """
        LOCAL AGFEMFESPACE
    """
  function AgFEMSpace(
    f::SingleFieldFESpace,
    bgcell_to_bgcellin::AbstractVector,
    shfns_g::CellField,
    dofs_g::CellDof,sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,
    bgcell_to_gcell::AbstractVector=1:length(bgcell_to_bgcellin))
  
    # Triangulation made of active cells
    trian_a = get_triangulation(f)
  
    # Build root cell map (i.e. aggregates) in terms of active cell ids
    D = num_cell_dims(trian_a)
    glue = get_glue(trian_a,Val(D))
    acell_to_bgcell = glue.tface_to_mface
    bgcell_to_acell = glue.mface_to_tface
    acell_to_bgcellin = collect(lazy_map(Reindex(bgcell_to_bgcellin),acell_to_bgcell))
    acell_to_acellin = collect(lazy_map(Reindex(bgcell_to_acell),acell_to_bgcellin))
    acell_to_gcell = lazy_map(Reindex(bgcell_to_gcell),acell_to_bgcell)
  
    # Build shape funs of g by replacing local funs in cut cells by the ones at the root
    # This needs to be done with shape functions in the physical domain
    # otherwise shape funs in cut and root cells are the same
    acell_phys_shapefuns_g = get_array(change_domain(shfns_g,PhysicalDomain()))
    acell_phys_root_shapefuns_g = lazy_map(Reindex(acell_phys_shapefuns_g),acell_to_acellin)
    root_shfns_g = GenericCellField(acell_phys_root_shapefuns_g,trian_a,PhysicalDomain())
  
    # Compute data needed to compute the constraints
    dofs_f = get_fe_dof_basis(f)
    shfns_f = get_fe_basis(f)
    acell_to_coeffs = dofs_f(root_shfns_g)
    acell_to_proj = dofs_g(shfns_f)
    acell_to_dof_ids = get_cell_dof_ids(f)
  
    aggdof_to_fdof, aggdof_to_dofs, aggdof_to_coeffs = GridapEmbedded.AgFEM._setup_agfem_constraints(
      num_free_dofs(f),
      acell_to_acellin,
      acell_to_dof_ids,
      acell_to_coeffs,
      acell_to_proj,
      acell_to_gcell)

    """
    This approach requires two sets of arrays and tables: 3 from hanging dofs, 3 from aggregated dofs
      hanging:    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs      
      aggregated: aggdof_to_fdof, aggdof_to_dofs, aggdof_to_coeffs

    The work is derived from the paper: https://arxiv.org/abs/2006.05373
    Especially important: Figure 3; Definition 2.3; Appendix A

    We require: 
        Partition the set of global dofs: Σ -> {Σʷᶠ,Σʷʰ,Σⁱᶠ,Σⁱʰ}
        wf: well-posed + free dofs
        wh: well-posed + hanging dofs
        if: ill-posed + free dofs
        ih: ill-posed + hanging dofs

    Note that Definition 2.3 states that a well-posed hanging dof that is constrained by an ill-posed free dof, must be a well-posed free dof.
    This is to avoid a circular constraint dependency (see Figure 3)

    A brief summary of Appendix A states that:

      Σʷᶠ: do nothing
      Σʷʰ: Equation 10 -> Σʷᶠ

      Σⁱᶠ: Equation 12 -> Σʷᶠ
            Equation 12 -> Σʷʰ: Equation 10 -> Σʷᶠ

      Σⁱʰ: Equation 9 -> Σʷᶠ
            Equation 9 -> Σⁱᶠ: Equation 12 -> Σʷᶠ
                          Σⁱᶠ: Equation 12 -> Σʷʰ: Equation 10 -> Σʷᶠ
    """
    print_flag = false      # to print sets of dofs

    Σⁱʰ = intersect(aggdof_to_fdof,sDOF_to_dof)                               # set of ill-posed hanging dofs: intersection of aggdof_to_fdof and sDOF_to_dof
    Σʷʰ = setdiff(sDOF_to_dof,aggdof_to_fdof)                                 # set of well-posed hanging dofs: difference of sDOF_to_dof and aggdof_to_fdof
    Σʷᶠ = setdiff(collect(get_free_dof_ids(f)),union(Σʷʰ,aggdof_to_fdof))     # all dofs that are not hanging or ill-posed free
    
    # indices required to expand constraints and apply Definition 2.3 to Σⁱᶠ
    ih_inds_hang = findall(x->x in Σⁱʰ,sDOF_to_dof)
    wh_inds = findall(x->x in Σʷʰ, sDOF_to_dof)

    # set of all ill-posed free dofs, but also a filter for Definition 2.3: set of ill-posed constraining dofs to a well-posed hanging dof = intersect(aggdof_to_fdof,sDOF_to_dofs[wh_inds].data)
    Σⁱᶠ = setdiff(setdiff(aggdof_to_fdof,sDOF_to_dof),intersect(aggdof_to_fdof,sDOF_to_dofs[wh_inds].data))
    if_inds = findall(x->x in Σⁱᶠ, aggdof_to_fdof)

    # 1) Σʷʰ: well-posed hanging dofs -> no modifications

    # 2) Σⁱᶠ: ill-posed free dofs -> check and replace hanging dofs
    M_if_new, C_if_new = expand_constraints(Σⁱᶠ, aggdof_to_dofs[if_inds], aggdof_to_coeffs[if_inds], Σʷʰ, sDOF_to_dofs[wh_inds], sDOF_to_coeffs[wh_inds])

    # 3) Σⁱʰ: ill-posed hanging dofs -> hanging constraints -> if ill-posed free dof -> 2) else go to 1)
    M_ih_new, C_ih_new = expand_constraints(Σⁱʰ, sDOF_to_dofs[ih_inds_hang], sDOF_to_coeffs[ih_inds_hang], Σⁱᶠ, M_if_new, C_if_new)

    # Concatenating all dofs, constraining dofs and constraining coefficients
    Σ = Σⁱᶠ
    append!(Σ,Σⁱʰ)
    append!(Σ,Σʷʰ)
    M = append_tables_globally(M_if_new,M_ih_new)
    M = append_tables_globally(M, sDOF_to_dofs[wh_inds])
    C = append_tables_globally(C_if_new,C_ih_new)
    C = append_tables_globally(C, sDOF_to_coeffs[wh_inds])

    if print_flag
      println("======================================")
      println("Σʷʰ: $(Σʷʰ)")
      println("======================================")
      println("Σⁱʰ: $(Σⁱʰ)")
      println("======================================")
      println("Σʷᶠ: $(Σʷᶠ)")
      println("======================================")
      println("Σⁱᶠ: $(Σⁱᶠ)")
      println("======================================")
      println("Is the partition complete: $(isequal(collect(get_free_dof_ids(f)),sort(union(union(Σⁱʰ,Σⁱᶠ),union(Σʷʰ,Σʷᶠ)))))")
      println("Check if there are recursive constraints: $(!isempty(intersect(Σ,reduce(vcat,collect(M)))))")
    end # if

    FESpaceWithLinearConstraints(Σ,M,C,f)
  end # function

function main(ranks)
    vtk_flag=false
    domain = (-1,1,-1,1)  # domain size
    N = 2                 # number of initial elements 
    order = 1             # element order
    threshold = 1.0#0.25  # aggregation threshold
    βag = 25.0
    hT = 2/(N^4)
    τ = βag / hT          # Nitsche parameter
    n_ref = 12            # number of requested refinements in cut elements

    """
        atan ranges from [-π/2 to π/2], atan2 ranges from [-π to π]; here range needs to be from [0 to 2π]
        see: https://nl.mathworks.com/matlabcentral/answers/9330-changing-the-atan-function-so-that-it-ranges-from-0-to-2-pi
    """

    α = 2/3
    θ(x) = mod(atan(x[2],x[1]),2π)
    r(x) = √(x[1]^2+x[2]^2)
    g(x) = (r(x)^α) * sin(α*θ(x))
    f(x) = 0.0

    cells = (N,N)
    coarse_model = CartesianDiscreteModel(domain,cells) 
    geo = helpers.pacman_fichera()
    dmodel=OctreeDistributedDiscreteModel(ranks,coarse_model,0)

    # refine on cut elements
    for i in 1:n_ref
        cutgeo = cut(dmodel.dmodel, geo)
        cut_vals = compute_bgcell_to_inoutcut(cutgeo,geo)
        ref_coarse_flags=map(ranks,partition(get_cell_gids(dmodel.dmodel)),local_views(cut_vals)) do rank,indices,cut_vals
            flags=zeros(Cint,length(indices))
            flags.=nothing_flag
            cut_indices = findall(cut_vals.==0)
            flags[cut_indices].=refine_flag
            flags
        end # do
        model,glue=Gridap.Adaptivity.adapt(dmodel,ref_coarse_flags);
        dmodel = model
    end # for
    bgmodel = dmodel
    cutgeo = cut(bgmodel, geo)

    strategy = AggregateCutCellsByThreshold(threshold)
    bgmodel,cutgeo,aggregates = aggregate(strategy, cutgeo)

    Ω_bg = Triangulation(bgmodel)
    Ω = Interior(cutgeo)
    Ωact = Triangulation(cutgeo, ACTIVE)
    Γ = EmbeddedBoundary(cutgeo)

    if vtk_flag
      writevtk(Ω_bg,"data/bg")
      writevtk(Ω,"data/phy")
      writevtk(Ωact,"data/act")
    end # if

    cut_vals = compute_bgcell_to_inoutcut(cutgeo,geo)
    act_inds = map(local_views(cut_vals)) do cut_vals
        findall(cut_vals.!=1)
    end # map
    inact_inds = map(local_views(cut_vals)) do cut_vals
        findall(cut_vals.==1)
    end # map

    reffe = ReferenceFE(lagrangian, Float64, order)
    spaces_wo_constraints = map(local_views(bgmodel),local_views(Ωact)) do m,t
        FESpace(m, reffe)
    end # do
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = helpers._full_constraints(dmodel,reffe,spaces_wo_constraints)
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = helpers._active_constraints(sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,act_inds,inact_inds,Ωact,spaces_wo_constraints,reffe)

    map(local_views(Ωact),local_views(Ω),local_views(Γ),local_views(sDOF_to_dof),local_views(sDOF_to_dofs),local_views(sDOF_to_coeffs),local_views(aggregates)) do Ωact,Ω,Γ,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs,aggregates
      # FE spaces
      V = AgFEMSpace(FESpace(Ωact,reffe),aggregates,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs)
      U = TrialFESpace(V)
      # Measures + normals
      dΩ = Measure(Ω,2*order)
      dΓ = Measure(Γ,2*order)
      n_Γ = get_normal_vector(Γ)
      # Weak form
      a(u,v) = ∫(∇(u)⋅∇(v))dΩ + ∫(τ*u*v - u*(n_Γ⋅∇(v)) - v*(n_Γ⋅∇(u)))dΓ 
      b(v) = ∫(v*f)dΩ + ∫(τ*v*g - (n_Γ⋅∇(v))*g)dΓ
      # Operator and solve 
      op = AffineFEOperator(a,b,U,V)
      uh = solve(op)
      writevtk(Ω,"data/solution_agfem",cellfields=["uh"=>uh,"u0"=>g,"f"=>f,"err"=>(uh-g)])
      println("L2 error norm: $(∑(∫((uh-g)*(uh-g))dΩ))")
    end # map
end # function

with_mpi() do distribute
    nparts = (1,1)
    ranks = distribute(LinearIndices((prod(nparts),)))
    main(ranks)
end # do
end # module