using Documenter
using DiffSensorFusion

makedocs(
    sitename = "DiffSensorFusion.jl",
    modules = [DiffSensorFusion],
    authors = "Rainer Rodrigues",
    repo = Remotes.GitHub("rainerrodrigues", "DiffSensorFusion.jl"),
    format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true"),
    pages = [
        "Home" => "index.md",
        "Guide" => "guide.md",
        "Performance and memory" => "performance.md",
        "API" => "api.md",
    ],
)

deploydocs(repo = "github.com/rainerrodrigues/DiffSensorFusion.jl.git", devbranch = "main")
