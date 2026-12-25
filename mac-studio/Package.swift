// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "TurnProCompanionMac",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "TurnProCompanionCore", targets: ["TurnProCompanionCore"]),
        .executable(name: "TurnProCompanionMac", targets: ["TurnProCompanionMac"])
    ],
    targets: [
        .target(
            name: "TurnProCompanionCore",
            path: "Sources/TurnProCompanionCore"
        ),
        .executableTarget(
            name: "TurnProCompanionMac",
            dependencies: ["TurnProCompanionCore"],
            path: "Sources/TurnProCompanionMac"
        ),
        .testTarget(
            name: "TurnProCompanionCoreTests",
            dependencies: ["TurnProCompanionCore"],
            path: "Tests/TurnProCompanionCoreTests"
        )
    ],
    swiftLanguageModes: [.v6]
)
