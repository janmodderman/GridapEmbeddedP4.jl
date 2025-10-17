module cutfem_fichera
using Gridap
using GridapEmbedded
using GridapDistributed
using GridapP4est
using MPI
using PartitionedArrays

include("auxiliary_functions.jl")

function main(ranks)
    vtk_flag=false
    domain = (-1,1,-1,1)  # domain size
    N = 2                 # number of initial elements 
    order = 1             # element order
    βag = 25.0
    hT = 2/(N^4)
    τ = βag / hT          # Nitsche parameter
    γh = 0.1/hT           # Ghost penalty parameter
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

    Ω_bg = Triangulation(bgmodel)
    Ω = Interior(cutgeo)
    Ωact = Triangulation(cutgeo, ACTIVE)
    Γ = EmbeddedBoundary(cutgeo)
    Λ = GhostSkeleton(cutgeo)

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

    n_Γ = get_normal_vector(Γ)
    n_Λ = get_normal_vector(Λ)
    dΩ = Measure(Ω,2*order)
    dΓ = Measure(Γ,2*order)
    dΛ = Measure(Λ,2*order)

    reffe = ReferenceFE(lagrangian, Float64, order)
    Vstd = FESpace(Ωact,reffe)

    spaces_wo_constraints = map(local_views(bgmodel),local_views(Ωact)) do m,t
        FESpace(m, reffe)
    end # do
    
    Vstd = helpers._add_constraints(bgmodel,reffe,spaces_wo_constraints,Ωact,act_inds,inact_inds)
    Ustd = TrialFESpace(Vstd)
    # Weak form
    a(u,v) = ∫(∇(u)⋅∇(v))dΩ + ∫(τ*u*v - u*(n_Γ⋅∇(v)) - v*(n_Γ⋅∇(u)))dΓ + ∫(γh*jump(∇(v)⋅n_Λ)*jump(∇(u)⋅n_Λ))dΛ
    b(v) = ∫(v*f)dΩ + ∫(τ*v*g - (n_Γ⋅∇(v))*g)dΓ
    # Operator and solve
    op = AffineFEOperator(a,b,Ustd,Vstd)
    uh = solve(op)
    writevtk(Ωact,"data/solution_cutfem",cellfields=["uh"=>uh,"u0"=>g,"f"=>f,"err"=>(uh-g)])
    println("L2 error norm: $(∑(∫((uh-g)*(uh-g))dΩ))")
end # function

with_mpi() do distribute
    nparts = (1,1)
    ranks = distribute(LinearIndices((prod(nparts),)))
    main(ranks)
end # do
end # module