module helpers
using Gridap
using GridapEmbedded
using GridapDistributed
using GridapP4est

using MPI
using PartitionedArrays

function replace_values!(arr::AbstractVector, map::Dict)
    for i in eachindex(arr)
        if haskey(map, arr[i])
            arr[i] = map[arr[i]]
        end
    end
    return arr
end

function _active_constraints(sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,act_inds,inact_inds,trian,spaces_wo_constraints,reffe)
    
    """
        sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = 
                            constraining_arrays(sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,act_inds,inact_inds,trian,spaces_wo_constraints)

        Constraining Arrays (CA) = sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs

            sDOF_to_dof =       [1, 2, 3, 4]                                ::Array
            sDOF_to_dofs =      [[10,11],[20,21],[30,31],[40,41]]           ::Gridap.Arrays.Table
            sDOF_to_coeffs =    [[0.5,0.5],[0.5,0.5],[0.5,0.5],[0.5,0.5]]   ::Gridap.Arrays.Table

        This function maps the dofs as present in the FESpace of the bgmodel/full triangulation to dofs present in the FESpace of the active model/triangulation
        Currently, we only get CA for the full bgmodel::OctreeDistributedDiscreteModel
        We know: all dofs in full triangulation and all dofs in active triangulation
        We need: CA for the active triangulation
        
        Approach:
            1) construct a dictionary that maps dofs in full triangulation to dofs in active triangulation
                a) we can do this because we know active cell id mask: get_cell_dof_ids(f)[act_inds] and get_cell_dof_ids(fact) have equal amount of cells
            2) find all dofs in full triangulation that are NOT in active triangulation -> these cannot be hanging dofs in active triangulation
                a) given inact_inds: get_cell_dof_ids(f)[inact_inds] to find all inactive dofs
            3) find all indices of inactive dofs in the full triangulation that are present in sDOF_to_dof; these indices are called rm_inds
            4) use rm_inds to delete data in CA at these indices
            5) use dictionary to map dofs from full to active triangulation for sDOF_to_dof and sDOF_to_dofs
            6) return sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs
    """

    """
        Build a map/dictionary from dof indices in the full triangulation, to dof indices in the active triangulation
    """
    dict = map(spaces_wo_constraints,local_views(trian),local_views(act_inds)) do f,t,act_inds
        fact = FESpace(t,reffe)
        A = get_cell_dof_ids(f)[act_inds]
        B = get_cell_dof_ids(fact)

        println("lengths: $(length(A)) == $(length(B)), full = $(length(get_cell_dof_ids(f)))")

        dict = Dict{Int, Int}()

        for i in eachindex(A)
            Ai = A[i]
            Bi = B[i]
            @assert length(Ai) == length(Bi)
            for j in eachindex(Ai)
                dict[Ai[j]] = Bi[j]
            end # for
        end # for
        dict
    end # map

    """
    Find all dof indices in the full triangulation that are inactive and are NOT in the active triangulation
    """
    inact_dof_ids = map(spaces_wo_constraints,local_views(act_inds),local_views(inact_inds)) do f,act_inds,inact_inds
        A = unique(reduce(vcat,get_cell_dof_ids(f)[inact_inds]))
        println("length Inactive Dofs; ",length(A))
        A
    end # map

    """
    Find all indices in sDOF_to_dof that are dof indices in the full triangulation that are part of these inactive dofs in the full triangulation        
    """
    rm_inds = map(local_views(sDOF_to_dof),local_views(inact_dof_ids)) do sDOF_to_dof,inact_dof_ids
        s = inact_dof_ids
        rm_inds= findall(x -> x in s, sDOF_to_dof)
        println("length rm_inds: $(length(rm_inds))")
        rm_inds
    end # map

    """
    remove all inactive dofs in full triangulation from sDOF_to_dof 
    """
    sDOF_to_dof = map(local_views(sDOF_to_dof),local_views(rm_inds)) do arr, rm
        println("length arr: $(length(arr))")
        deleteat!(arr,rm)
        println("length sDOF_to_dof: $(length(arr))")
        arr
    end # map
    """
    remove all inactive dofs in full triangulation from sDOF_to_dofs
    """
    sDOF_to_dofs = map(local_views(sDOF_to_dofs),local_views(rm_inds)) do arr, rm
        lofl = [collect(row) for row in arr]
        deleteat!(lofl,rm)
        println("length sDOF_to_dofs ",length(Gridap.Arrays.Table(lofl)))
        Gridap.Arrays.Table(lofl)
    end # map

    """
    remove all inactive dofs in full triangulation from sDOF_to_coeffs 
    """
    sDOF_to_coeffs = map(local_views(sDOF_to_coeffs),local_views(rm_inds)) do arr, rm
        lofl = [collect(row) for row in arr]
        deleteat!(lofl,rm)
        println("length sDOF_to_coeffs ",length(Gridap.Arrays.Table(lofl)))
        Gridap.Arrays.Table(lofl)
    end # map

    """
    Use the map/dictionary to map the dofs in sDOF_to_dof from full triangulation dof id to active triangulation dof id
    """
    sDOF_to_dof = map(local_views(dict),local_views(sDOF_to_dof)) do d, sDOF_to_dof
        replace_values!(sDOF_to_dof,d)
        println("length sDOF_to_dof: $(length(sDOF_to_dof))")
        sDOF_to_dof
    end # map


    """
    Use the map/dictionary to map the dofs in sDOF_to_dofs from full triangulation dof id to active triangulation dof id
    """
    sDOF_to_dofs = map(local_views(dict),local_views(sDOF_to_dofs)) do d, sDOF_to_dofs
        data = sDOF_to_dofs.data
        replace_values!(data,d)
        Gridap.Arrays.Table(data,sDOF_to_dofs.ptrs)
    end # map

    """
    Check if there are any Recursive constraints: values in sDOF_to_dof that are also in sDOF_to_dofs
    """
    map(local_views(sDOF_to_dof),local_views(sDOF_to_dofs)) do sDOF_to_dof,sDOF_to_dofs
        println("CHECK FOR RECURSIVE CONSTRAINTS:")
        s = Set(sDOF_to_dof)
        println("RECURSIVE CONSTRAINTS IN HANGING: ",isempty([ [x for x in sub if x in s] for sub in sDOF_to_dofs ]))
    end # map

    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs
end # function

function _full_constraints(model,reffe,spaces_wo_constraints)
    Dc = 2
    ref_constraints = GridapP4est._build_constraint_coefficients_matrix_in_ref_space(model.pXest_refinement_rule_type,
                        Dc, 
                        reffe)
    face_subface_ldof_to_cell_ldof = Vector{Vector{Vector{Vector{Int32}}}}(undef, Dc-1)
    face_subface_ldof_to_cell_ldof[Dc-1] = 
                    GridapP4est._generate_face_subface_ldof_to_cell_ldof(model.pXest_refinement_rule_type, Dc-1, Dc, reffe)
    basis, reffe_args, reffe_kwargs = reffe
    polytope = Dc==2 ? QUAD : HEX
    cell_reffe = ReferenceFE(polytope, basis, reffe_args...; reffe_kwargs...)
    """
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs for FULL TRIANGULATION
    """
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs =
    GridapP4est.generate_constraints(model, 
        spaces_wo_constraints, 
        cell_reffe, 
        ref_constraints, 
        face_subface_ldof_to_cell_ldof)
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs
end # function 


function _add_constraints(model::OctreeDistributedDiscreteModel,
    reffe,
    spaces_wo_constraints,trian,act_inds,inact_inds;
    conformity=nothing,
    kwargs...) #where {Dc}
    Dc = 2

    """
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs for FULL TRIANGULATION
    """
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = _full_constraints(model,reffe,spaces_wo_constraints)

    """
    Map sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs from FULL TRIANGULATION to ACTIVE TRIANGULATION
    """
    sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs = _active_constraints(sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs,act_inds,inact_inds,trian,spaces_wo_constraints,reffe)

    """
    Build FE spaces on active triangulation
    """
    spaces_wo_constraints_active = map(local_views(trian)) do t
        FESpace(t,reffe)
    end # map

    spaces_w_constraints = map(spaces_wo_constraints_active,
        sDOF_to_dof,
        sDOF_to_dofs,
        sDOF_to_coeffs) do V, sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs
        # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: fe_space_wo_constraints_cell_dof_ids=$(get_cell_dof_ids(V))")
        Gridap.FESpaces.FESpaceWithLinearConstraints(sDOF_to_dof, sDOF_to_dofs, sDOF_to_coeffs, V)
    end
    local_cell_dof_ids = map(spaces_w_constraints,sDOF_to_dof) do Vc,sDOF_to_dof
        result = GridapP4est.fe_space_with_linear_constraints_cell_dof_ids(Vc,sDOF_to_dof)
        # println("[$(MPI.Comm_rank(MPI.COMM_WORLD))]: fe_space_with_linear_constraints_cell_dof_ids=$(result)")
        result
    end

    nldofs = map(num_free_dofs,spaces_w_constraints)
    cell_gids = GridapDistributed.generate_cell_gids(trian)
    gids = GridapDistributed.generate_gids(cell_gids,local_cell_dof_ids,nldofs)
    vector_type = GridapDistributed._find_vector_type(spaces_w_constraints,gids)
    GridapDistributed.DistributedSingleFieldFESpace(spaces_w_constraints,gids,trian,vector_type)
end # function


function slanted_square(α;L=1,x0=Point(0,0),name="square",edges=["edge$i" for i in 1:4])
    e1 = VectorValue(cos(α),sin(α))
    e2 = VectorValue(-sin(α),cos(α))
  
    plane1=plane(x0=x0-0.5*L*e2,v=-e2,name=edges[1])
    plane2=plane(x0=x0+0.5*L*e2,v=+e2,name=edges[2])
    plane3=plane(x0=x0-0.5*L*e1,v=-e1,name=edges[3])
    plane4=plane(x0=x0+0.5*L*e1,v=+e1,name=edges[4])
  
    geo12 = intersect(plane1,plane2)
    geo34 = intersect(plane3,plane4)
  
    intersect(geo12,geo34,name=name)
end # function

function pacman_fichera()
    geo1 = disk(1,x0=VectorValue(0,0))
    geo2 = slanted_square(45/180*π;L=2,x0=Point(2*√(2)/2,0))
    setdiff(geo1,geo2)
end # function

end # module 