# Cantor Diagram

An Interactive Software Framework for Visualizing and Classifying Four-Parameter Compositional Data in 2D.

The Cantor Diagram provides a flexible, domain-independent framework for the visualization, comparison, and classification of four-component compositional data.

## Interactive web application

The application is publicly accessible at:

https://cantordiagram.streamlit.app/

No local installation or programming knowledge is required.

## Python scripts

### cantor_general_streaml.py

Main Python script of the interactive Streamlit-based Cantor Diagram application.

The software provides the following functionalities:

- User-defined compositional parameters
- Manual and Excel-based subgroup definition
- Automatic derivation of subgroup ranges from raw data
- Generation of valid integer-based compositions
- Interactive two-dimensional visualization
- Quantitative compositional overlap analysis
- Aitchison, log-Euclidean, and Mahalanobis distance analysis (diagonal covariance approximation)
- Distance-based classification of individual observations
- Customizable visualization settings and magnified views
- Graphical and statistical data export

### cantor_full_space_classification.py

Standalone Python script for the rule-based visualization and classification of four-component compositional space using the Cantor diagram.

The provided implementation reproduces the sandstone classification of Pettijohn et al. (1987) presented in Fig. 6 of the accompanying article and can be adapted to other rule-based classification systems.

## Example datasets

The `examples` directory contains Excel files for reproducing the clay mineral examples presented in Figs. 4 and 5 of the accompanying article.

- `ranges_clay_mineral_subgroups_.xlsx`: Compositional ranges of 13 clay mineral subgroups.
- `example_datapoints_.xlsx`: Six individual clay mineral compositions for distance-based classification.

## Local installation

Python 3.12 is recommended.

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Run the interactive application:

```bash
streamlit run cantor_general_streaml.py
```

Run the rule-based sandstone classification:

```bash
python cantor_full_space_classification.py
```

Chromium or Google Chrome is required for static figure export via Kaleido.


## License

This software is released under the MIT License.
See the [LICENSE](LICENSE) file for details.


## Author

Wolfgang Knierzinger

Federal Agency for Water Management, Austria

Contact: wolfgang.knierzinger@baw.at
