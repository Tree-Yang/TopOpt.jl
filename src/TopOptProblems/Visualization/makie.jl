using .GLMakie: Makie
using LinearAlgebra: norm
using .GLMakie: lift, cam3d!, Point3f0, Vec3f0, Figure, Auto
using .GLMakie: DataAspect, Axis, labelslidergrid!, set_close_to!, labelslider!, LScene
using GLMakie.GeometryBasics
using ColorSchemes
using GeometryBasics: GLTriangleFace
using ..TopOptProblems: getcloaddict

################################
# Credit to Simon Danisch for the conversion code below

# https://github.com/JuliaPlots/AbstractPlotting.jl/blob/f16321dee2c77ac9c753fed9b1074a2df7b10db8/src/utilities/utilities.jl#L188
# https://github.com/JuliaPlots/AbstractPlotting.jl/blob/444813136a506eba8b5b03e2125c7a5f24e825cb/src/conversions.jl#L522
function Makie.to_vertices(nodes::Vector{<:Ferrite.Node})
    return Point3f0.([n.x for n in nodes])
end

function Makie.to_triangles(cells::AbstractVector{<:Ferrite.Cell})
    tris = GLTriangleFace[]
    for cell in cells
        to_triangle(tris, cell)
    end
    return tris
end

# https://github.com/JuliaPlots/AbstractPlotting.jl/blob/444813136a506eba8b5b03e2125c7a5f24e825cb/src/conversions.jl#L505
function to_triangle(tris, cell::Union{Ferrite.Hexahedron,QuadraticHexahedron})
    nodes = cell.nodes
    push!(tris, GLTriangleFace(nodes[1], nodes[2], nodes[5]))
    push!(tris, GLTriangleFace(nodes[5], nodes[2], nodes[6]))

    push!(tris, GLTriangleFace(nodes[6], nodes[2], nodes[3]))
    push!(tris, GLTriangleFace(nodes[3], nodes[6], nodes[7]))

    push!(tris, GLTriangleFace(nodes[7], nodes[8], nodes[3]))
    push!(tris, GLTriangleFace(nodes[3], nodes[8], nodes[4]))

    push!(tris, GLTriangleFace(nodes[4], nodes[8], nodes[5]))
    push!(tris, GLTriangleFace(nodes[5], nodes[4], nodes[1]))

    push!(tris, GLTriangleFace(nodes[1], nodes[2], nodes[3]))
    return push!(tris, GLTriangleFace(nodes[3], nodes[1], nodes[4]))
end

function to_triangle(tris, cell::Union{Ferrite.Tetrahedron,Ferrite.QuadraticTetrahedron})
    nodes = cell.nodes
    push!(tris, GLTriangleFace(nodes[1], nodes[3], nodes[2]))
    push!(tris, GLTriangleFace(nodes[3], nodes[4], nodes[2]))
    push!(tris, GLTriangleFace(nodes[4], nodes[3], nodes[1]))
    return push!(tris, GLTriangleFace(nodes[4], nodes[1], nodes[2]))
end

function to_triangle(
    tris, cell::Union{Ferrite.Quadrilateral,Ferrite.QuadraticQuadrilateral}
)
    nodes = cell.nodes
    push!(tris, GLTriangleFace(nodes[1], nodes[2], nodes[3]))
    return push!(tris, GLTriangleFace(nodes[3], nodes[4], nodes[1]))
end

function to_triangle(tris, cell::Union{Ferrite.Triangle,Ferrite.QuadraticTriangle})
    nodes = cell.nodes
    return push!(tris, GLTriangleFace(nodes[1], nodes[2], nodes[3]))
end

function Makie.convert_arguments(P, x::AbstractVector{<:Ferrite.Node{N,T}}) where {N,T}
    return convert_arguments(P, reinterpret(Point{N,T}, x))
end

################################

"""
    function visualize(problem::StiffnessTopOptProblem{dim,T};
        u=undef,
        topology=undef,
        cloaddict=undef,
        undeformed_mesh_color=(:black, 1.0),
        cell_colors=undef,
        colormap=ColorSchemes.Spectral_10,
        cell_color_alpha=undef,
        deformed_mesh_color=(:cyan, 0.4),
        vector_arrowsize=1.0,
        vector_linewidth=1.0,
        default_support_scale=1.0,
        default_load_scale=1.0,
        scale_range=1.0,
        default_exagg_scale=1.0,
        exagg_range=1.0,
    ) where {dim,T}

Visualizer based on [Makie.jl](https://makie.juliaplots.org/stable/index.html). We take advantage of the interactive
functionality provided by `GLMakie.jl`. To use the interactive backend, please activate `GLMakie` by following instructions [here](https://makie.juliaplots.org/stable/documentation/backends/).

Note that if you want to export publication-quality vector graphics, you can still use `CairoMakie` backend and `save("name.pdf", fig)` with the figure handle return by `visualize`, even though the visualization window does not show up.
So we recommend using `GLMakie` backend until you are satisfied, and switch backend to export the high-quality figures.

# Inputs

- `problem`: continuum topopt problem

# Optional arguments

- `u=undef`: nodal displacement vector (dim `n_dof`). 
    Usually got from `solver.vars = x_you_want; solver(); u = solver.u;`. If `undef`, assumed to be a zero vector.
- `topology=undef` : desired topology density vector (dim `n_cells`). If `undef`, assume all cells are included. 
    For display, we apply a transparency of `x[i]` to `cell[i]` to see all the gray-scale cells, not only the black and white ones.
- `cloaddict=undef` : Dict(node_id => load vector). If `undef`, the dict will be parsed from the problem by `getcloaddict(problem)`.
- `undeformed_mesh_color=dim==2 ? (:black, 1.0) : (:gray, 0.4)` : color used for displaying the undeformed mesh.
- `cell_colors=undef` : Vector (dim `n_cells`) of a value per cell to show the color map. If this is used, `undeformed_mesh_color` will be ignored.
- `colormap=ColorSchemes.Spectral_10` : color map used to show `cell_color`. See [catalog](https://juliagraphics.github.io/ColorSchemes.jl/stable/catalogue/) for more options.
- `cell_color_alpha=undef` : alpha value used to display the cell_color.
    If `undef`, `topology` values will be used on the cells.
- `deformed_mesh_color=(:cyan, 0.4)` : color used for displaying deformed mesh if `u` is specified.
- `vector_arrowsize=1.0` : the vector arrow size used for displaying loads and supports vectors.
- `vector_linewidth=1.0` : line width for loads and supports vectors.
- `default_support_scale=1.0` : the default support scale used in the slider.
- `default_load_scale=1.0` : the default load scale used in the slider.
- `scale_range=1.0` : the upper limit of the sliders controlling the support and load scale sliders.
- `default_exagg_scale=1.0` : default deformation exaggeration scale.
- `exagg_range=1.0` : the upper limit of the slider controlling the deformation exaggeration slider.

# Returns
- `Makie.Figure` handle

"""
function visualize(
    problem::StiffnessTopOptProblem{dim,T};
    u=undef,
    topology=undef,
    cloaddict=undef,
    undeformed_mesh_color=dim==2 ? (:black, 1.0) : (:gray, 0.4),
    cell_colors=undef,
    colormap=ColorSchemes.Spectral_10,
    cell_color_alpha=undef,
    deformed_mesh_color=(:cyan, 0.4),
    display_supports=true,
    vector_arrowsize=1.0,
    vector_linewidth=1.0,
    default_support_scale=1.0,
    default_load_scale=1.0,
    scale_range=1.0,
    default_exagg_scale=1.0,
    exagg_range=1.0,
) where {dim,T}
    mesh = problem.ch.dh.grid
    node_dofs = problem.metadata.node_dofs
    nnodes = Ferrite.getnnodes(mesh)

    given_u = u!==undef
    cloaddict = cloaddict===undef ? getcloaddict(problem) : cloaddict

    mesh_cells = mesh.cells
    nodes = mesh.nodes
    topology = topology == undef ? ones(T, length(mesh_cells)) : topology

    # * initialize the makie scene
    fig = Figure() # resolution=(800, 800)

    #TODO make this work without creating a Node
    if dim == 2
        ax1 = Axis(fig[1, 1])
        # tightlimits!(ax1)
        # ax1.aspect = AxisAspect(1)
        ax1.aspect = DataAspect()
    else
        # https://jkrumbiegel.github.io/MakieLayout.jl/v0.3/layoutables/#LScene-1
        # https://makie.juliaplots.org/stable/cameras.html#D-Camera
        # ax1 = layout[1, 1] = LScene(scene, camera = cam3d!, raw = false)
        ax1 = LScene(fig[1, 1]; scenekw=(camera=cam3d!, raw=false), height=750)
    end
    # TODO show the ground mesh in another Axis https://makie.juliaplots.org/stable/makielayout/grids.html
    # ax1.title = "TopOpt result"

    # * support / load appearance / deformatione exaggeration control
    if display_supports
        condition_lsgrid = labelslidergrid!(
            fig,
            ["support scale", "load scale"],
            [
                LinRange(0.0:0.01:scale_range),
                LinRange(0.0:0.01:scale_range),
            ];
            width=Auto(),
        )
        set_close_to!(condition_lsgrid.sliders[1], default_support_scale)
        set_close_to!(condition_lsgrid.sliders[2], default_load_scale)
        fig[2, 1] = condition_lsgrid.layout
    end
    if given_u
        deform_lsgrid = labelslidergrid!(
            fig,
            ["deformation exaggeration",],
            [
                LinRange(0.0:0.01:exagg_range),
            ];
            width=Auto(),
        )
        set_close_to!(deform_lsgrid.sliders[1], default_exagg_scale)
        fig[3, 1] = deform_lsgrid.layout
    end

    # * undeformed mesh
    if dim == 2
        nodes = Vector{Ferrite.Node}(undef, nnodes)
        for (i, node) in enumerate(mesh.nodes)
            nodes[i] = Ferrite.Node((node.x[1], node.x[2], zero(T)))
        end

        # we need to assign a color to each vertice
        if cell_colors === undef
            node_alphas = zeros(T, nnodes)
            for i in 1:nnodes
                for (cellid, _) in problem.metadata.node_cells[i]
                    node_alphas[i] += topology[cellid]
                end
                node_alphas[i] /= length(problem.metadata.node_cells[i])
            end
            undeformed_mesh_color = [(undeformed_mesh_color[1],t) for t in node_alphas]
            deformed_mesh_color = [(deformed_mesh_color[1],t) for t in node_alphas]
            poly_colors = [(undeformed_mesh_color[1],t) for t in topology]
        else
            # * customized color per cell, can be used to display e.g. stress
            @assert length(cell_colors) == length(topology)
            val_range = maximum(cell_colors) - minimum(cell_colors)
            scaled_cell_colors = (cell_colors .- minimum(cell_colors)) / val_range

            poly_colors = [(ColorSchemes.get(colormap, ccolor), cell_color_alpha===undef ? t : cell_color_alpha) for (ccolor, t) in zip(scaled_cell_colors, topology)]
            Makie.Colorbar(fig[1, 2], colormap = colormap,
                highclip = :black, lowclip = :white, 
                ticks = minimum(cell_colors):val_range/10:maximum(cell_colors),
                limits = (minimum(cell_colors), maximum(cell_colors)), 
            )
        end

        # * vector of polygons, this will display each cell's density more faithfully
        # since it directly set the color to each polygon, not by interpolating on point attributs
        ps = [Polygon([Point2f0(nodes[nid].x[1], nodes[nid].x[2]) for nid in cell.nodes]) for cell in mesh_cells]
        Makie.poly!(ps, color = poly_colors)
    else
        if cell_colors !== undef
            @warn "Per-cell color display in 3D is not supported yet!"
        end
        mesh_cells = mesh.cells[Bool.(round.(Int, topology))]
        Makie.mesh!(ax1, nodes, mesh_cells; color=undeformed_mesh_color, shading=false)
    end

    # * deformed mesh
    if given_u
        u = reshape(u[node_dofs], dim, nnodes)
        if dim == 2
            u = [u; zeros(T, 1, nnodes)]
        end
        exagg_deformed_nodes = lift(
            s -> [
                Ferrite.Node(Tuple([node.x[j] + s * u[j, i] for j in 1:3])) for
                (i, node) in enumerate(nodes)
            ],
            deform_lsgrid.sliders[1].value,
        )
        # new_nodes = Vector{Ferrite.Node}(undef, length(nodes))
        Makie.mesh!(ax1, exagg_deformed_nodes, mesh_cells; color=deformed_mesh_color)
    end

    if display_supports
        # TODO pressure loads?
        # * load vectors
        if cloaddict !== undef
            if length(cloaddict) > 0
                loaded_nodes = Point3f0.(nodes[node_ind].x for (node_ind, _) in cloaddict)
                Makie.arrows!(
                    ax1,
                    loaded_nodes,
                    lift(
                        s -> Vec3f0.(s .* load_vec for (_, load_vec) in cloaddict),
                        condition_lsgrid.sliders[1].value,
                    );
                    linecolor=:purple,
                    arrowcolor=:purple,
                    arrowsize=vector_arrowsize,
                    linewidth=vector_linewidth,
                )
                Makie.scatter!(ax1, loaded_nodes) #, markersize = lift(s -> s * 3, lsgrid.sliders[2].value))
            end
        end

        # * support vectors
        for (nodeset_name, node_ids) in mesh.nodesets
            vectors = []
            if occursin("fixed_u1", nodeset_name)
                push!(vectors, [1.0, 0.0, 0.0])
            elseif occursin("fixed_u2", nodeset_name)
                push!(vectors, [0.0, 1.0, 0.0])
            elseif occursin("fixed_u3", nodeset_name)
                push!(vectors, [0.0, 0.0, 1.0])
            elseif occursin("fixed_all", nodeset_name)
                push!(vectors, [1.0, 0.0, 0.0])
                push!(vectors, [0.0, 1.0, 0.0])
                push!(vectors, [0.0, 0.0, 1.0])
            else
                continue
            end
            fixed_nodes = Point3f0.(nodes[node_ind].x for node_ind in node_ids)
            for v in vectors
                Makie.arrows!(
                    ax1,
                    fixed_nodes,
                    lift(s -> [Vec3f0(s .* v) for nid in node_ids], condition_lsgrid.sliders[2].value);
                    linecolor=:orange,
                    arrowcolor=:orange,
                    arrowsize=vector_arrowsize,
                    linewidth=vector_linewidth,
                )
            end
            Makie.scatter!(ax1, fixed_nodes) #, markersize = lift(s -> s * 3, lsgrid.sliders[1].value))
        end
    end # end if display_supports

    return fig
end