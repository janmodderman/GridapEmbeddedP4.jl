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
    #   println(new_dofs)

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
    # println(M_new_rows)
  
    # Wrap new rows in Tables
    M_new = Gridap.Arrays.Table(M_new_rows)
    C_new = Gridap.Arrays.Table(C_new_rows)
    # println(M_new)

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
    # bgmodel_gids = GridapDistributed.generate_cell_gids(trian)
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

    # local_cell_dof_ids = map(spaces,sDOF_to_dof) do Vc,sDOF_to_dof
    #     sDOF_to_dof=[222, 223, 224, 225, 226, 228, 229, 230, 231, 232, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 247, 248, 249, 250, 252, 254, 255, 256, 257, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 273, 274, 275, 276, 277]
    #     result = GridapP4est.fe_space_with_linear_constraints_cell_dof_ids(Vc,sDOF_to_dof)
    #     println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: fe_space_with_linear_constraints_cell_dof_ids=$(result)")
    #     result
    # end # map

    # trian =get_triangulation(f)
    # trian = GridapDistributed.add_ghost_cells(get_triangulation(f))
    trian_gids = GridapDistributed.generate_cell_gids(trian)
    cell_to_cellin = GridapEmbedded.Distributed._active_aggregates(bgcell_to_bgcellin)
    cell_to_ldofs = GridapEmbedded.Distributed.cell_ldof_to_mdof(spaces,cell_to_cellin)

    
    # map(local_views(cell_to_ldofs)) do cell_to_ldofs
    #     println(cell_to_ldofs)
    # end # map

    # sDOF_to_dof = map(sDOF_to_dof) do sDOF_to_dof
    #     sDOF_to_dof = [222, 223, 224, 225, 226, 228, 229, 230, 231, 232, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 247, 248, 249, 250, 252, 254, 255, 256, 257, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 273, 274, 275, 276, 277]
    # end # map
 

    nldofs = map(num_free_dofs,spaces)
    map(local_views(nldofs)) do a 
        println(a)
    end
    gids = trian_gids#GridapDistributed.generate_gids(trian_gids,cell_to_ldofs,nldofs)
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
        Filter hanging constraints and agfem constraints:
        1) ill posed hanging dof -> find index and remove from sDOF_to_dof -> remove from sDOF_to_dofs and sDOF_to_coeffs using index
        2) aggdof_to_fdof is hanging dof -> identify hanging index in sDOF_to_dof; and identify aggregated index in aggdof_to_fdof
            a) then copy data from sDOF_to_dofs and sDOF_to_coeffs using hanging index
            b) replace data from aggdof_to_dofs at aggregated index using data from sDOF_to_dofs from a)
            c) MULTIPLY coefficients at aggdof_to_coeffs at aggregated index by data from sDOF_to_coeffs from a)

            REWRITE THIS SEE APPENDIX A OF PAPER
    """

    """
        Partition the set of global dofs Σ -> {Σʷᶠ,Σʷʰ,Σⁱᶠ,Σⁱʰ}
        wf: well-posed + free dofs
        wh: well-posed + hanging dofs
        if: ill-posed + free dofs
        ih: ill-posed + hanging Dofs

        Σʷᶠ: do nothing
        Σʷʰ: Equation 10 -> Σʷᶠ

        Σⁱᶠ: Equation 12 -> Σʷᶠ
             Equation 12 -> Σʷʰ: Equation 10 -> Σʷᶠ

        Σⁱʰ: Equation 9 -> Σʷᶠ
             Equation 9 -> Σⁱᶠ: Equation 12 -> Σʷᶠ
                           Σⁱᶠ: Equation 12 -> Σʷʰ: Equation 10 -> Σʷᶠ

    """





      # see paper Definition 2.3 for this code
      # identify the hanging dofs that are supposed to be aggregated and remove them from sDOF_to_dof  
    #   println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: pre sDOF_to_dof=$(sDOF_to_dof)")
    #   println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: pre sDOF_to_dofs=$(sDOF_to_dofs)")
    #   println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: pre sDOF_to_coeffs=$(sDOF_to_coeffs)")

    Σⁱʰ = intersect(aggdof_to_fdof,sDOF_to_dof)
    Σⁱᶠ = setdiff(aggdof_to_fdof,sDOF_to_dof)
    Σʷʰ = setdiff(sDOF_to_dof,aggdof_to_fdof)
    Σʷᶠ = setdiff(collect(get_free_dof_ids(f)),union(Σʷʰ,aggdof_to_fdof))
    # println("======================================")
    # println("Σⁱʰ: $(Σⁱʰ)")
    # println("======================================")
    # println("Σⁱᶠ: $(Σⁱᶠ)")
    # println("======================================")
    # println("Σʷʰ: $(Σʷʰ)")
    # println("======================================")
    # println("Σʷᶠ: $(Σʷᶠ)")

    println("Is the partition proper: $(isequal(collect(get_free_dof_ids(f)),sort(union(union(Σⁱʰ,Σⁱᶠ),union(Σʷʰ,Σʷᶠ))))))")
        
    ih_inds = findall(x->x in Σⁱʰ,sDOF_to_dof)
    ih_inds2 = findall(x->x in Σⁱʰ,aggdof_to_fdof)
    wh_inds = findall(x->x in Σʷʰ, sDOF_to_dof)
    if_inds = findall(x->x in Σⁱᶠ, aggdof_to_fdof)

    # println("aggregated constraint dofs of Σⁱᶠ: $(aggdof_to_dofs[if_inds])")
    # println("aggregated constraint coeffs of Σⁱᶠ: $(aggdof_to_coeffs[if_inds])")
    # println("======================================")
    # println("aggregated constraint dofs of Σⁱʰ: $(aggdof_to_dofs[ih_inds2])")
    # println("aggregated constraint coeffs of Σⁱʰ: $(aggdof_to_coeffs[ih_inds2])")
    # println("======================================")
    # println("hanging constraint dofs of Σⁱʰ: $(sDOF_to_dofs[ih_inds])")
    # println("hanging constraint coeffs of Σⁱʰ: $(sDOF_to_coeffs[ih_inds])")
    # println("======================================")
    # println("hanging constraint dofs of Σʷʰ: $(sDOF_to_dofs[wh_inds])")
    # println("hanging constraint coeffs of Σʷʰ: $(sDOF_to_coeffs[wh_inds])")



    # println("indices hanging array: $(ih_inds), indices aggregated array: $(ih_inds2)")
    # println("hanging Σⁱʰ: $(sDOF_to_dof[ih_inds]), aggregated Σⁱʰ: $(aggdof_to_fdof[ih_inds2])")

    # ill-posed hanging: first becomes ill-posed and well-posed free, then transforms into well-posed free and well-posed hanging, then enforce hanging constraints
    """
        For all hanging ill-posed dofs: 
            find: contraining dofs:
                if constraining dof is ill-posed:
                    identify ill-posed dof and substituted aggregate -> well-posed
                else 
                    well-posed
                end
                    Then find hanging dofs in constraining dofs 
                        if hanging dof:
                            replace dof by constraining dofs and replace coeffs
    """

    # For well-posed hanging dofs, find all constraining dofs that are ill-posed and set these to well-posed
    result = intersect(collect(sDOF_to_dofs[wh_inds]),aggdof_to_fdof)
    println("Well posed hanging dof, but ill-posed constraining dof: $(!isempty(result))")
    if !isempty(result)
        rm_inds = findall(x -> x in aggdof_to_fdof, result)
        # rm_inds = findall(x -> x in result, aggdof_to_fdof)

        t = aggdof_to_dofs
        all_inds = eachindex(t)
        re_inds = setdiff(all_inds,rm_inds)

        aggdof_to_fdof
        aggdof_to_dofs = Gridap.Arrays.Table(t[re_inds])
        aggdof_to_coeffs = Gridap.Arrays.Table(aggdof_to_coeffs[re_inds])
        # THIS CODE MIGHT NOT WORK
    end # if 

    # 1) Σʷʰ: well-posed hanging dofs -> no modifications
    new_sDOF_to_dof = Σʷʰ
    new_sDOF_to_dofs = sDOF_to_dofs[wh_inds]
    new_sDOF_to_coeffs = sDOF_to_coeffs[wh_inds]

    # 2) Σⁱᶠ: ill-posed free dofs -> check and replace hanging dofs
    M_if_new2, C_if_new2 = expand_constraints(Σⁱᶠ, aggdof_to_dofs[if_inds], aggdof_to_coeffs[if_inds], Σʷʰ, sDOF_to_dofs[wh_inds], sDOF_to_coeffs[wh_inds])


    # 3) Σⁱʰ: ill-posed hanging dofs -> hanging constraints -> if ill-posed free dof -> 2) else go to 1)
    M_ih_new, C_ih_new = expand_constraints(Σⁱʰ, sDOF_to_dofs[ih_inds], sDOF_to_coeffs[ih_inds], Σⁱᶠ, M_if_new2, C_if_new2)

    # Concatenating all dofs, constraining dofs and constraining coefficients
    Σ = Σⁱᶠ
    append!(Σ,Σⁱʰ)
    append!(Σ,new_sDOF_to_dof)


    M = append_tables_globally(M_if_new2,M_ih_new)
    # println(length(M))
    M = append_tables_globally(M, new_sDOF_to_dofs)
    # println(length(M))
    C = append_tables_globally(C_if_new2,C_ih_new)
    C = append_tables_globally(C, new_sDOF_to_coeffs)


    # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: aggdof_to_fdof=$(aggdof_to_fdof)")
    # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: aggdof_to_dofs=$(aggdof_to_dofs)")
    # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: aggdof_to_coeffs=$(aggdof_to_coeffs)")

    # println("length(aggdof_to_fdof) = $(length(aggdof_to_fdof)), length(dof) = $(length(Σ))")

    # println("length M: $(length(M)); length C: $(length(C))")

    # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: post dof=$(Σ)")
    # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: post dofs=$(M)")
    # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: post coeffs=$(C)")

    FESpaceWithLinearConstraints(Σ,M,C,f)
  end

if ! MPI.Initialized()
    MPI.Init()
end

function main(ranks)
    domain = (-1,1,-1,1)
    N = 6
    order = 1
    threshold = 0.25#1.0
    βag = 25.0
    hT = 2/(N^4)
    τ = βag / hT
    γh = 0.1/hT


    # g(x) = √(x[1]^2+x[2]^2)^(2/3)*sin(2/3*atan(x[2]/x[1]))
    """
        atan ranges from [-π/2 to π/2], atan2 ranges from [-π to π]; here range needs to be from [0 to 2π]
        see: https://nl.mathworks.com/matlabcentral/answers/9330-changing-the-atan-function-so-that-it-ranges-from-0-to-2-pi
    """

    α = 2/3
    θ(x) = mod(atan(x[2],x[1]),2π)
    r(x) = √(x[1]^2+x[2]^2)
    g(x) = (r(x)^α) * sin(α*θ(x))
    f(x) = 0.0#-tr(∇∇(g)(x))

    cells = (N,N)
    coarse_model = CartesianDiscreteModel(domain,cells) 
    geo = helpers.pacman_fichera()

    # bgmodel=UniformlyRefinedForestOfOctreesDiscreteModel(ranks,coarse_model,4)
    dmodel=OctreeDistributedDiscreteModel(ranks,coarse_model,0)
  # function refine_LB(dmodel,geo)
    # refine on cut elements
    # for i in 1:6
    #     cutgeo = cut(dmodel.dmodel, geo)
    #     cut_vals = compute_bgcell_to_inoutcut(cutgeo,geo)
    #     ref_coarse_flags=map(ranks,partition(get_cell_gids(dmodel.dmodel)),local_views(cut_vals)) do rank,indices,cut_vals
    #         flags=zeros(Cint,length(indices))
    #         flags.=nothing_flag
    #         cut_indices = findall(cut_vals.==0)
    #         flags[cut_indices].=refine_flag
    #         flags
    #     end # do
    #     model,glue=Gridap.Adaptivity.adapt(dmodel,ref_coarse_flags);
    #     dmodel = model
    # end # for

    cutgeo = cut(dmodel.dmodel,geo)
    # count = 1

    ref_coarse_flags=map(ranks,partition(get_cell_gids(dmodel.dmodel))) do rank,indices
      flags=zeros(Cint,length(indices))
      flags.=nothing_flag
      
      flags[1]=refine_flag
      flags[own_length(indices)]=refine_flag

      # To create some unbalance
      if (rank%2==0 && own_length(indices)>1)
          flags[div(own_length(indices),2)]=refine_flag
      end
      flags
    end # do
    model,glue=Gridap.Adaptivity.adapt(dmodel,ref_coarse_flags);


    function amr_step(dmodel;count=1)
    bgmodel = dmodel

    println("pre-aggregate: ",bgmodel)

    cutgeo = cut(bgmodel, geo)

    strategy = AggregateCutCellsByThreshold(threshold)
    bgmodel,cutgeo,aggregates = aggregate(strategy, cutgeo)
    println("post-aggregate: ",bgmodel)


    Ω_bg = Triangulation(bgmodel)
    Ω = Interior(cutgeo)
    Ωact = Triangulation(cutgeo, ACTIVE)

    cut_vals = compute_bgcell_to_inoutcut(cutgeo,geo)
    act_inds = map(local_views(cut_vals)) do cut_vals
        findall(cut_vals.!=1)
    end # map
    inact_inds = map(local_views(cut_vals)) do cut_vals
        findall(cut_vals.==1)
    end # map

    # writevtk(Ω_bg,"data/bg")
    # writevtk(Ω,"data/phy")
    # writevtk(Ωact,"data/act")

    Γ = EmbeddedBoundary(cutgeo)
    n_Γ = get_normal_vector(Γ)
    Λ = GhostSkeleton(cutgeo)
    n_Λ = get_normal_vector(Λ)

    dΩ = Measure(Ω,2*order)
    dΓ = Measure(Γ,2*order)
    dΛ = Measure(Λ,2*order)

    reffe = ReferenceFE(lagrangian, Float64, order)
    Vstd = FESpace(Ωact,reffe)
    # V = AgFEMSpace(Vstd,aggregates)

    spaces_wo_constraints = map(local_views(bgmodel),local_views(Ωact)) do m,t
        FESpace(m, reffe)
    end
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = helpers._full_constraints(dmodel,reffe,spaces_wo_constraints)

    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = helpers._active_constraints(sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,act_inds,inact_inds,Ωact,spaces_wo_constraints,reffe)

    # Vstd = AgFEMSpace(bgmodel,Ωact,Vstd,aggregates,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs)


    # Vstd = helpers._add_constraints(bgmodel,reffe,spaces_wo_constraints,Ωact,act_inds,inact_inds)
    # stop

    map(local_views(Ωact),local_views(Ω),local_views(Γ),local_views(sDOF_to_dof),local_views(sDOF_to_dofs),local_views(sDOF_to_coeffs),local_views(aggregates)) do Ωact,Ω,Γ,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs,aggregates

    Vstd = AgFEMSpace(FESpace(Ωact,reffe),aggregates,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs)

    # Vstd = GridapEmbedded.AgFEMSpace(FESpace(Ωact,reffe),aggregates)
    # Vstd = AgFEMSpace(FESpace(Ωact,reffe),aggregates,sDOF_to_dof,sDOF_to_dofs,sDOF_to_coeffs)
    Ustd = TrialFESpace(Vstd)

    dΩ = Measure(Ω,2*order)
    dΓ = Measure(Γ,2*order)
    n_Γ = get_normal_vector(Γ)


    a(u,v) = ∫(∇(u)⋅∇(v))dΩ + ∫(τ*u*v - u*(n_Γ⋅∇(v)) - v*(n_Γ⋅∇(u)))dΓ #+ ∫(γh*jump(∇(v)⋅n_Λ)*jump(∇(u)⋅n_Λ))dΛ
    b(v) = ∫(v*f)dΩ + ∫(τ*v*g - (n_Γ⋅∇(v))*g)dΓ

    op = AffineFEOperator(a,b,Ustd,Vstd)
    uh = solve(op)
    writevtk(Ωact,"data/solution_agfem_$(count)",cellfields=["uh"=>uh,"u0"=>g,"f"=>f,"err"=>(uh-g)])
    println((uh-g))
    end # map
  end # function
  amr_step(model;count=1)


  # refine_LB(dmodel, geo)
end # function

with_mpi() do distribute
    nparts = (1,1)
    ranks = distribute(LinearIndices((prod(nparts),)))
    main(ranks)
end # do

# if MPI.Comm_size(MPI.COMM_WORLD) == 1
#     with_mpi() do distribute
#         nparts = (1,1)
#         ranks = distribute(LinearIndices((prod(nparts),)))
#         main(ranks)
#     end # do
# else 
#     MPI.Abort(MPI.COMM_WORLD,0)
# end # if

end # module