/**
 * CropMosaic System Architecture (Mermaid.js Diagram)
 * Paste the template string contents into https://mermaid.live or any Mermaid renderer.
 */

const cropMosaicArchitectureDiagram = `flowchart TD
    subgraph UI["Frontend Dashboard"]
        A["Farmer Inputs<br/>Soil, Climate & Farm Constraints"]
        B["What-If Scenario<br/>Climate & Water Overrides"]
        C["Visualizations<br/>Portfolios, Deltas & Warnings"]
    end

    subgraph Filter["Suitability Filtering"]
        G["Crop_recommendation.csv<br/>22 Baseline Crops"]
        H["L1 Suitability Ranker<br/>8 Supported / 14 Excluded"]
        G --> H
    end

    subgraph ML["ML Yield Pipeline"]
        I["Random Forest Pipeline<br/>Val R²: 0.7734 | Test R²: 0.7022"]
        J["Metadata & Checks<br/>Range Warnings & Reliability"]
        K["Yield Prediction (kg/ha)"]
        I --> K
        J --> K
    end

    subgraph Opt["NSGA-II Optimization"]
        L["NSGA-II Engine<br/>pop=80, gen=150, max 5 crops"]
        M["Max Profit & Min Water<br/>Water & Budget Constraints"]
        N["3 Pareto Strategies<br/>Conservative · Balanced · Aggressive"]
        L --> M --> N
    end

    A --> H
    B --> H
    H -->|8 Candidate Crops| K
    K -->|Predicted Yields| L
    N --> C
`;

if (typeof module !== "undefined" && module.exports) {
    module.exports = { cropMosaicArchitectureDiagram };
}
